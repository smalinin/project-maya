"""Small Ergo GGUF fixtures. Run from CTest or pass --gpu for the real CUDA graph."""
import argparse
from pathlib import Path
import math
import os
import random
import struct
import subprocess
import tempfile


def fixture(parts, *, bad=None, constant_output=None, head_dim=4, iq2=False, magnitude=None, basis=None,
            context=64, both_routed=False, compact=None, mixed_q2=False, top_k=2, quant_projections=False):
    rng = random.Random(871901)
    width, hidden = (256,256) if iq2 or magnitude else (8,12)
    vocab = 8
    expert_counts = compact if compact is not None else (4,4) if both_routed else (0,4)
    tensor_maps = [{}, {}]
    recipes = []
    rotated = []

    def weight(name, shape, shard=0, kind=0, constant=None):
        mx = ("token_embd.weight","output.weight","attn_qkv.weight","attn_q.weight","attn_k.weight",
              "attn_v.weight","attn_output.weight","ffn_up.weight","ffn_down.weight",
              "ffn_up_shexp.weight","ffn_down_shexp.weight")
        role = name.split(".",2)[-1] if name.startswith("blk.") else name
        if quant_projections and role in mx:
            if "_shexp" in role:
                blocks = (struct.pack("<ee",.002,.001)+rng.randbytes(140) for _ in range(math.prod(shape)//256))
                tensor_maps[shard][name]=(shape,12,b"".join(blocks))
            else:
                blocks = (struct.pack("<e",.002)+rng.randbytes(32) for _ in range(math.prod(shape)//32))
                tensor_maps[shard][name]=(shape,8,b"".join(blocks))
            return
        if magnitude and len(shape)==2 and shape[0]%32==0 and name.split(".")[-2]+"."+name.split(".")[-1] in mx:
            k,n = shape
            exps = [rng.randrange(121,127) for _ in range(k*n//32)]
            codes = [rng.randrange(16,54) | (128 if rng.randrange(2) else 0) for _ in range(k*n)]
            if magnitude=="gold":
                # Decode the BF16-exact binary fractions independently of the CUDA bit operations.
                values = [math.ldexp((-1 if c&128 else 1)*(1+((c&7)/8)),((c>>3)&15)-7+exps[i//32]-127)
                          for i,c in enumerate(codes)]
                tensor_maps[shard][name]=(shape,0,struct.pack(f"<{len(values)}f",*values))
            else:
                tensor_maps[shard][name]=(shape,43,bytes(codes))
                if bad!="magnitude-scales":
                    # Put the scales in a different shard to exercise global tensor lookup.
                    tensor_maps[1][name.removesuffix(".weight")+".scale"]=([k//32,n],24,bytes(exps))
                if name!="token_embd.weight":
                    recipes.append(name)
            return
        data = [constant if constant is not None else rng.uniform(-0.2,0.2)
                for _ in range(math.prod(shape))]
        tensor_maps[shard][name] = (shape, kind, struct.pack(f"<{len(data)}f", *data))

    def expert_weight(name, shape, shard=0):
        if basis is not None:
            name = name.replace(".weight",".rht256.weight")
        if not iq2:
            weight(name,shape,shard=shard)
            return
        assert shape[0]%256==0
        if mixed_q2 and name == "blk.1.ffn_down_exps.weight":
            # Q2_K uses 16 scale bytes, 64 two-bit codes and two half scales.
            q2 = (rng.randbytes(80)+struct.pack("<ee",.004,.003) for _ in range(math.prod(shape)//256))
            tensor_maps[shard][name]=(shape,10,b"".join(q2))
            return
        # Finite half scales and valid IQ2_S/IQ2_XXS code bytes.
        kind, payload = (16,64) if basis is not None or iq2 == 16 else (22,80)
        data = (struct.pack("<e",rng.uniform(.001,.003))+rng.randbytes(payload) for _ in range(math.prod(shape)//256))
        values=b"".join(data)
        tensor_maps[shard][name]=(shape,kind,values)
        if basis is not None:
            sig=0xcbf29ce484222325
            for b in values[:4096]:
                sig=((sig^b)*0x100000001b3)&((1<<64)-1)
            masks = bytes((i*37 + (19 if "up_exps" in name else 227)) % 256 for i in range(shape[0]//8))
            rotated.append(f"{name} {sig:016x} {masks.hex()}")

    weight("token_embd.weight", [width,vocab])
    weight("output_norm.weight", [width], constant=1)
    weight("output.weight", [width,vocab], constant=constant_output)
    for layer, expert_n in enumerate(expert_counts):
        p = f"blk.{layer}."
        for name in ("attn_norm","post_attention_norm","attn_resid_scale","ffn_norm",
                     "post_ffw_norm","ffn_resid_scale"):
            weight(p+name+".weight",[width],constant=1)
        if magnitude:
            for j,(norm,gate) in enumerate((("post_attention_norm","attn_resid_scale"),
                                           ("post_ffw_norm","ffn_resid_scale"))):
                logits = [(i % 23 - 11)/3 + layer - j for i in range(width)]
                norms = [1 + (i % 7)/8 for i in range(width)]
                if magnitude=="gold":
                    s = [1/(1+math.exp(-x)) for x in logits]
                    norms = [x*y for x,y in zip(norms,s)]
                    logits = [math.sqrt(1-x*x) for x in s]
                for name,values in ((norm,norms),(gate,logits)):
                    tensor_maps[0][p+name+".weight"]=([width],0,struct.pack(f"<{width}f",*values))
        for name in ("attn_q_norm","attn_k_norm"):
            weight(p+name+".weight",[head_dim],constant=1)
        if magnitude and layer==1:
            for proj, heads in (("q",2),("k",1),("v",1)):
                weight(p+f"attn_{proj}.weight",[width,heads*head_dim])
        else:
            weight(p+"attn_qkv.weight",[width,4*head_dim])
        weight(p+"attn_output.weight",[2*head_dim,width])
        if not expert_n:
            weight(p+"ffn_up.weight",[width,hidden])
            weight(p+"ffn_down.weight",[hidden,width])
        else:
            weight(p+"ffn_gate_inp.weight",[width,expert_n])
            weight(p+"exp_probs_b.bias",[expert_n])
            if iq2:
                # The same two experts get all rows, including a group larger than the tile.
                tensor_maps[0][p+"exp_probs_b.bias"]=([expert_n],0,struct.pack(f"<{expert_n}f",2.,4.,*([0.]*(expert_n-2))))
            expert_weight(p+"ffn_up_exps.weight",[width,hidden,expert_n])
            expert_weight(p+"ffn_down_exps.weight",[hidden,width,expert_n],shard=1)
            weight(p+"ffn_post_exp_norm.weight",[width,expert_n],constant=1)
            weight(p+"ffn_up_shexp.weight",[width,hidden])
            weight(p+"ffn_down_shexp.weight",[hidden,width])
            weight(p+"ffn_post_shexp_norm.weight",[width],constant=1)
    if magnitude=="encoded":
        aliases = {"attn_resid_scale":"post_attention_res_scale","ffn_resid_scale":"post_ffw_res_scale",
                   "ffn_post_exp_norm":"ffn_exp_out_norm","ffn_post_shexp_norm":"ffn_shexp_out_norm"}
        for tensors in tensor_maps:
            for name in list(tensors):
                fields=name.split(".")
                if fields[-2] in aliases:
                    fields[-2]=aliases[fields[-2]]
                    tensors[".".join(fields)]=tensors.pop(name)
    total = sum(map(len,tensor_maps))
    if bad == "duplicate":
        tensor_maps[1]["output.weight"] = tensor_maps[0]["output.weight"]
        total += 1
    if bad == "unsupported":
        # F16 is a known storage type, but cannot be used for RMS weights.
        name = "output_norm.weight"
        tensor_maps[0][name] = ([width],1,struct.pack("<8e",*[1]*width))
    if bad == "shape":
        tensor_maps[0]["output_norm.weight"] = ([4],0,struct.pack("<4f",*[1]*4))
    if bad == "absent":
        del tensor_maps[0]["blk.0.attn_output.weight"]
        total -= 1

    def text(x):
        b = x.encode()
        return struct.pack("<Q",len(b))+b

    def entry(key, type_, payload):
        return text(key)+struct.pack("<I",type_)+payload

    vals = {"block_count":len(expert_counts),"context_length":context,"embedding_length":width,"feed_forward_length":hidden,
            "attention.head_count":2,"attention.head_count_kv":1,"attention.key_length":head_dim,
            "attention.value_length":head_dim,"attention.sliding_window":3,"leading_dense_block_count":int(not expert_counts[0]),
            "expert_count":max(expert_counts),"expert_used_count":top_k,"expert_gating_func":2,
            "expert_shared_count":1,"expert_feed_forward_length":hidden,"expert_shared_feed_forward_length":hidden}
    if compact is not None:
        del vals["expert_count"], vals["attention.value_length"]
    for i, (part, tensors) in enumerate(zip(parts,tensor_maps)):
        meta = [entry("split."+name,4,struct.pack("<I",x)) for name,x in
                (("no",i),("count",2),("tensors.count",total))]
        if i == 0:
            meta += [entry("general.architecture",8,text("ergo"))]
            meta += [entry("ergo."+key,4,struct.pack("<I",v)) for key,v in vals.items()]
            meta += [entry("ergo."+key,6,struct.pack("<f",v)) for key,v in
                     (("attention.layer_norm_rms_epsilon",1e-12),("rope.freq_base",1e6),("expert_weights_scale",2**.5))]
            meta += [entry("ergo.expert_weights_norm",7,b"\x01")]
            if compact is not None:
                stored = (0,4) if bad=="compact-count-size" else (0,1,7) if bad=="compact-topk" else \
                         (0,4,8) if bad=="compact-shape" else expert_counts
                meta += [entry("ergo.expert_count",9,struct.pack(f"<IQ{len(stored)}I",4,len(stored),*stored))]
            meta += [entry("ergo.attention.sliding_window_pattern",9,struct.pack("<IQ",7,len(expert_counts))+
                           bytes([1]+[0]*(len(expert_counts)-1)))]
            if magnitude=="encoded":
                val = "unknown" if bad=="magnitude-recipe" else "mxfp8_e4m3_b32_ue8m0_nearest"
                meta += [entry("ergo.operand_recipe.version",4,struct.pack("<I",1)),
                         entry("ergo.operand_recipe.tensors",9,struct.pack("<IQ",8,len(recipes))+b"".join(map(text,recipes))),
                         entry("ergo.operand_recipe.recipes",9,struct.pack("<IQ",8,len(recipes))+text(val)*len(recipes))]
            if basis is not None:
                meta += [entry("magnitude.input_basis.kind",8,text("rht256")),
                         entry("magnitude.input_basis.version",4,struct.pack("<I",1)),
                         entry("magnitude.input_basis.seed",10,struct.pack("<Q",934))]
            meta += [entry("tokenizer.ggml.tokens",9,struct.pack("<IQ",8,vocab)+b"".join(text("<mask>" if t==7 else str(t)) for t in range(vocab)))]
        data, headers = bytearray(), bytearray()
        for name, (shape, type_, values) in tensors.items():
            headers += text(name)+struct.pack("<I"+"Q"*len(shape)+"IQ",len(shape),*shape,type_,len(data))
            data += values
            data += b"\0"*((-len(data))%32)
        h = struct.pack("<4sIQQ",b"GGUF",3,len(tensors),len(meta))+b"".join(meta)+headers
        part.write_bytes(h+b"\0"*((-len(h))%32)+data)
    if bad == "truncated":
        parts[1].write_bytes(parts[1].read_bytes()[:-64])
    if bad == "missing":
        parts[1].unlink()

    if basis is not None:
        basis.write_text("MAYA-ERGO-RHT256 1 934\n"+"\n".join(rotated)+"\n")

    return {name: (shape, struct.unpack(f"<{math.prod(shape)}f", values))
            for tensors in tensor_maps for name, (shape, kind, values) in tensors.items() if kind == 0}


def draft_fixture(path, preferred=1, *, wrong_vocab=False, width=8, context_sensitive=False):
    """Minimal F32 DSpark with a controlled Markov preference and a wrapping window."""
    rng = random.Random(2315)
    fmt = bytearray()

    def text(x):
        b = x.encode()
        return struct.pack("<Q",len(b))+b

    def entry(key,t,payload):
        return text(key)+struct.pack("<I",t)+payload

    scalar = {"embedding_length":width,"feed_forward_length":12,"attention.head_count":2,
              "attention.head_count_kv":1,"attention.key_length":4,"attention.value_length":4,
              "attention.sliding_window":3,"block_size":4,"block_count":1}
    meta=[entry("general.architecture",8,text("dflash")),
          entry("dflash.target_layers",9,struct.pack("<IQii",5,2,0,1)),
          entry("dflash.attention.sliding_window_pattern",9,struct.pack("<IQB",7,1,1)),
          entry("dflash.sample_from_anchor",7,b"\x01"),
          entry("dflash.has_confidence_head",7,b"\x01"),
          entry("tokenizer.ggml.mask_token_id",4,struct.pack("<I",7)),
          entry("tokenizer.ggml.tokens",9,struct.pack("<IQ",8,8)+
                b"".join(text("<mask>" if i==7 else "wrong" if wrong_vocab and i==1 else str(i)) for i in range(8)))]
    meta += [entry("dflash."+k,4,struct.pack("<I",v)) for k,v in scalar.items()]
    meta += [entry("dflash."+k,6,struct.pack("<f",v)) for k,v in
             (("rope.freq_base",1e6),("attention.layer_norm_rms_epsilon",1e-12))]
    values = {}
    def put(name,shape,const=None):
        values[name]=(shape,[rng.uniform(-0.2,0.2) if const is None else const for _ in range(math.prod(shape))])
    put("fc.weight",[width*2,width])
    put("enc.output_norm.weight",[width],1)
    put("output_norm.weight",[width],1)
    put("markov_w1.weight",[4,8])
    put("markov_w2.weight",[4,8])
    values["markov_w2.bias"]=([8],[100. if i==preferred else 0. for i in range(8)])
    put("conf_proj.weight",[width+4],None if context_sensitive else 0.0)
    put("conf_proj.bias",[1],4)
    for k in ("attn_norm","ffn_norm"):
        put("blk.0."+k+".weight",[width],1)
    for k in ("attn_q_norm","attn_k_norm"):
        put("blk.0."+k+".weight",[4],1)
    for k, shape in (("attn_q",[width,8]),("attn_k",[width,4]),("attn_v",[width,4]),("attn_output",[8,width]),
                     ("ffn_up",[width,12]),("ffn_down",[12,width]),("ffn_gate",[width,12])):
        put("blk.0."+k+".weight",shape)
    # Model the large, unnormalized V seen in real Ergo DSpark. Narrowing
    # these projections to half produces Inf and the drafter stops proposing.
    shape, data = values["blk.0.attn_v.weight"]
    values["blk.0.attn_v.weight"] = (shape,[w * 1e8 for w in data])
    vals=bytearray()
    for name,(shape,data) in values.items():
        fmt += text(name)+struct.pack("<I"+"Q"*len(shape)+"IQ",len(shape),*shape,0,len(vals))
        vals += struct.pack(f"<{len(data)}f",*data)
        vals += b"\0"*((-len(vals))%32)
    h = struct.pack("<4sIQQ",b"GGUF",3,len(values),len(meta))+b"".join(meta)+fmt
    path.write_bytes(h+b"\0"*((-len(h))%32)+vals)


def reference(weights, ids):
    """Independent scalar graph. Used only on this fixture, not as the production runtime."""
    def vec(name):
        return weights[name][1]

    def product(name, x, expert=0):
        shape, w = weights[name]
        count = shape[1]
        width = shape[0]
        offset = expert*count*width
        return [sum(a*b for a,b in zip(w[offset+r*width:offset+(r+1)*width],x))
                for r in range(count)]

    def norm(x, gain):
        rate = 1/math.sqrt(sum(y*y for y in x)/len(x)+1e-12)
        return [a*rate*b for a,b in zip(x,gain)]

    def scaled_residual(branch, old, scope, which):
        n = scope+("post_attention_norm.weight" if which == "attn" else "post_ffw_norm.weight")
        g = scope+which+"_resid_scale.weight"
        return [a+b*c for a,b,c in zip(norm(branch,vec(n)),old,vec(g))]

    def f16(x):
        return struct.unpack("<e",struct.pack("<e",x))[0]

    def rotary(x, pos):
        y = []
        for i in range(0,len(x),2):
            angle = pos*(1e6)**(-(i%4)/4)
            c, s = math.cos(angle), math.sin(angle)
            y.extend((x[i]*c-x[i+1]*s, x[i]*s+x[i+1]*c))
        return y

    memories = [[] for name in weights if name.endswith(".attn_qkv.weight")]
    for pos, token in enumerate(ids):
        x = vec("token_embd.weight")[token*8:(token+1)*8]
        for layer, cache in enumerate(memories):
            p = f"blk.{layer}."
            qkv = product(p+"attn_qkv.weight",norm(x,vec(p+"attn_norm.weight")))
            q = norm(qkv[:4],vec(p+"attn_q_norm.weight"))+norm(qkv[4:8],vec(p+"attn_q_norm.weight"))
            k = norm(qkv[8:12],vec(p+"attn_k_norm.weight"))
            if layer == 0:
                q,k = rotary(q,pos),rotary(k,pos)
            cache.append(([f16(z) for z in k],[f16(z) for z in qkv[12:]]))
            if layer == 0 and len(cache) > 3:
                del cache[0]
            attn = []
            for h in range(2):
                score = [sum(a*b for a,b in zip(q[4*h:4*h+4],cc))/2 for cc,_ in cache]
                m = max(score)
                w = [math.exp(z-m) for z in score]
                attn += [sum(wi*cache[i][1][c] for i,wi in enumerate(w))/sum(w) for c in range(4)]
            r = scaled_residual(product(p+"attn_output.weight",attn),x,p,"attn")
            f = norm(r,vec(p+"ffn_norm.weight"))
            def ffn(suffix="", expert=0):
                return product(p+f"ffn_down{suffix}.weight",
                               [max(0,y)**2 for y in product(p+f"ffn_up{suffix}.weight",f,expert)], expert)
            if p+"ffn_up.weight" in weights:
                branch = ffn()
            else:
                branch = norm(ffn("_shexp"),vec(p+"ffn_post_shexp_norm.weight"))
                scores = [1/(1+math.exp(-z)) for z in product(p+"ffn_gate_inp.weight",f)]
                bias = vec(p+"exp_probs_b.bias")
                chosen = sorted(range(len(scores)),key=lambda j: (-(scores[j]+bias[j]),j))[:2]
                for expert in chosen:
                    a = scores[expert]*2**.5/sum(scores[j] for j in chosen)
                    v = norm(ffn("_exps",expert),vec(p+"ffn_post_exp_norm.weight")[expert*8:(expert+1)*8])
                    branch = [y+a*z for y,z in zip(branch,v)]
            x = scaled_residual(branch,r,p,"ffn")
    return product("output.weight",norm(x,vec("output_norm.weight")))


def check_tail_rewind(parts, run, work, gpu):
    fixture(parts,head_dim=128,compact=(0,4,7),context=320)
    draft = Path(work)/"rewind-draft.gguf"
    draft_fixture(draft,context_sensitive=True)
    # Force both the 3-row attention window and the 129-row state ring to wrap.
    rng = random.Random(27631)
    original = [rng.randrange(8) for _ in range(276)]
    cut = original[:-65]
    branch = cut + [(original[len(cut)]+1)%8,2,6]
    edge = original[:-128]
    deep = edge[:-1]
    cases = [(original,0,0), (cut,0,len(cut)), (branch,4,len(cut)),
             (edge,4,len(edge)), (deep,3,0)]
    # Keep one known generated token, generate 65 more, then resume at that token.
    anchor = [(original[0]+1)%8, *original[1:160]]
    continued = [*anchor, 7]
    cases.extend([(anchor,1,0), (continued,65,len(continued)), (continued,4,len(continued))])

    def command(ids, length):
        return f"GEN {length} "+",".join(map(str,ids))+" temperature=0.8 seed=32 think_budget=0 think_end=7\n"

    for label, opts in (
        ("serial", ("--prefill-batch","1")),
        ("pipeline", ("--prefill-batch","64","--prefill-attention","batched","--prefill-pipeline","2")),
        ("dspark", ("--prefill-batch","32","--prefill-attention","batched","--dspark",str(draft),
                    "--draft-verify","batch","--draft-max","3")),
    ):
        def execute(cold):
            logits = Path(work)/f"rewind-{label}-{cold}.bin"
            trace = Path(work)/f"rewind-{label}-{cold}.trace"
            extra = ("--trace",str(trace)) if label=="dspark" else ()
            commands = "".join(("WRAP\n" if cold else "")+command(ids,length) for ids,length,_ in cases)
            r = run("--serve","--max-context","320",*opts,*extra,"--logits-out",str(logits),input=commands,**gpu)
            assert r.returncode==0 and "ERR " not in r.stdout,r
            lines = r.stdout.splitlines()
            done = [line.split() for line in lines if line.startswith("DONE ")]
            assert [int(f[8]) for f in done]==[0 if cold else reuse for _,_,reuse in cases],done
            assert [int(f[1]) for f in done]==[length for _,length,_ in cases],done
            proposals = [l for l in trace.read_text().splitlines() if l.startswith("draft ")] if extra else []
            if extra: assert proposals
            return logits.read_bytes(),[l for l in lines if l.startswith("T ")],proposals

        warm, cold = execute(False), execute(True)
        assert len(warm[0])==len(cases)*8*4 and warm==cold,label


def check_draft_fast_target(parts, run, work, gpu):
    fixture(parts,head_dim=128,compact=(0,8,11),iq2=16,mixed_q2=True,top_k=8,context=1200)
    draft = Path(work)/"fast-target-dspark.gguf"
    env = {**gpu["env"], "MAYA_ERGO_GPU_ROUTER":"1", "MAYA_ERGO_TG_GRAPHS":"1",
           "MAYA_ERGO_TG_KV_SPLIT_MIN":"1024", "MAYA_ERGO_TG_KV_TILE_MIN":"0"}
    rng = random.Random(6215)
    ids = ",".join(str(rng.randrange(8)) for _ in range(1039))
    prompt = f"GEN 8 {ids} temperature=0\n"

    def run_mode(depth, draft_mode):
        logits=Path(work)/f"fast-target-{draft_mode}-{depth}.bin"
        opts=("--dspark",str(draft),"--draft-verify",draft_mode,"--draft-max","1") if draft_mode else ()
        r=run("--serve","--max-context","1200","--layer-split","1,2","--prefill-batch","64",
              "--prefill-attention","batched","--prefill-experts","grouped",
              "--prefill-pipeline",str(depth),"--logits-out",str(logits),*opts,input=prompt,env=env)
        assert r.returncode==0 and "ERR " not in r.stdout,r
        lines=r.stdout.splitlines()
        stat=dict(v.split("=",1) for v in next(l for l in reversed(lines) if l.startswith("STAT ")).split()[1:])
        assert len(logits.read_bytes())==8*4
        tokens=[int(l.split()[1]) for l in lines if l.startswith("T ")]
        assert len(tokens)==8,r
        return (tokens,logits.read_bytes()), {k:int(v) for k,v in stat.items() if v.isdigit()}

    base,stat0=run_mode(8,None)
    draft_fixture(draft,preferred=base[0][1],width=256,context_sensitive=True)
    eager,stat1=run_mode(1,"serial")
    pipeline,stat8=run_mode(8,"serial")
    assert pipeline==eager==base,(pipeline,eager,base)
    assert stat0["pp_pipeline_pairs"]==stat8["pp_pipeline_pairs"]==8 and stat1["pp_pipeline_pairs"]==0
    assert 0<stat1["ds_accepted"]==stat8["ds_accepted"]
    assert stat1["ds_offered"]==stat8["ds_offered"]
    for stat in (stat0,stat1,stat8):
        assert stat["gpu_routed_layers"]==stat["tg_gpu1_graph_layers"]==16,stat
        assert stat["tg_gpu1_kv_split"]>0,stat

    batch1,seq=run_mode(1,"batch")
    batch8,par=run_mode(8,"batch")
    assert batch8==batch1
    assert seq["ds_accepted"]==par["ds_accepted"]
    assert 0<seq["ds_offered"]==par["ds_offered"]
    assert par["pp_pipeline_pairs"]==8 and par["gpu_routed_layers"]==par["tg_gpu1_graph_layers"]==0,par


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ergo-test-") as work:
        parts = [Path(work)/f"test-{n:05}-of-00002.gguf" for n in (1,2)]

        def run(*opts, **kwargs):
            return subprocess.run([args.engine,"--gguf",str(parts[0]),*opts],capture_output=True,
                                  text=True,timeout=60,**kwargs)
        for bad, msg in (("missing","00002-of"),
                         ("truncated","ffn_down_exps.weight"),
                         ("duplicate","duplicate tensor"),
                         ("unsupported","unsupported Ergo tensor type"),
                         ("shape","unexpected Ergo tensor shape"),
                         ("absent","missing Ergo tensor")):
            fixture(parts,bad=bad)
            r = run("--check")
            assert r.returncode != 0 and msg in r.stderr, r
        weights = fixture(parts)
        r = run("--check")
        assert r.returncode == 0 and "2 shards" in r.stdout and "(1 SWA)" in r.stdout, r
        r = run("--plan","--gpu-budget-mib","2048,2048","--max-context","16")
        assert r.returncode == 0 and "GPU 0 layers 0-0" in r.stdout and "GPU 1 layers 1-1" in r.stdout, r
        r = run("--plan","--gpu-budget-mib","1","--max-context","16")
        assert r.returncode and "budget does not cover reserve" in r.stderr, r
        r = run("--plan","--gpu-budget-mib","2048","--max-context","65")
        assert r.returncode and "context outside model limit" in r.stderr, r
        for bad, msg in (("compact-count-size","one integer per layer"),
                         ("compact-topk","expert_count at layer 1"),
                         ("compact-shape","blk.2.ffn_gate_inp.weight")):
            fixture(parts,compact=(0,4,7),bad=bad)
            r=run("--check")
            assert r.returncode and msg in r.stderr,r
        fixture(parts,compact=(0,4,7),iq2=16,mixed_q2=True)
        r=run("--check")
        assert r.returncode==0 and "11 routed experts" in r.stdout,r
        r=run("--plan","--gpu-budget-mib","2048,2048","--max-context","16","--layer-split","2,1")
        assert r.returncode==0 and "non-resident routed weights=0" in r.stdout,r
        weights=fixture(parts)
        for value in ("0","513"):
            r = run("--check","--prefill-batch",value)
            assert r.returncode and "--prefill-batch" in r.stderr,r
        for value in ("33","128","256","512"):
            r = run("--check","--prefill-batch",value)
            assert r.returncode==0,r
        # A maximum width larger than the context must not allocate unreachable rows.
        short=["--plan","--gpu-budget-mib","2048,2048","--max-context","16","--prefill-batch"]
        assert run(*short,"512").stdout==run(*short,"16").stdout
        r = run("--check","--draft-verify","unknown")
        assert r.returncode and "--draft-verify" in r.stderr,r
        r = run("--check","--prefill-attention","unknown")
        assert r.returncode and "--prefill-attention" in r.stderr,r
        r = run("--check","--prefill-batch","4","--prefill-attention","batched")
        assert r.returncode and "128-wide heads" in r.stderr,r
        for value in ("0","9"):
            r = run("--check","--prefill-batch","4","--prefill-pipeline",value)
            assert r.returncode and "--prefill-pipeline" in r.stderr,r
        r = run("--check","--prefill-pipeline","2")
        assert r.returncode and "requires --prefill-batch" in r.stderr,r
        r = run("--check","--prefill-batch","4","--prefill-experts","other")
        assert r.returncode and "--prefill-experts" in r.stderr,r
        r = run("--check","--prefill-experts","grouped")
        assert r.returncode and "requires --prefill-batch" in r.stderr,r
        r = run("--check","--expert-cache-slots","129")
        assert r.returncode and "--expert-cache-slots" in r.stderr,r
        r = run("--check","--prefill-batch","8","--expert-cache-slots","32","--prefill-expert-cache-slots","33")
        assert r.returncode and "must not exceed --expert-cache-slots" in r.stderr,r
        r = run("--check","--expert-cache-slots","32","--prefill-expert-cache-slots","16")
        assert r.returncode and "requires --prefill-batch" in r.stderr,r
        r = run("--plan","--gpu-budget-mib","2048,2048","--max-context","16","--expert-cache-slots","32")
        assert r.returncode==0 and r.stdout.count("cache_slots=0")==2 and "non-resident routed weights=0.0" in r.stdout,r
        r = run("--plan","--gpu-budget-mib","2048,2048","--max-context","16","--prefill-batch","8",
                "--expert-cache-slots","32","--prefill-expert-cache-slots","16")
        assert r.returncode==0 and r.stdout.count("cache_slots=0 prefill_slots=0 decode_slots=0")==2,r
        profile = Path(work)/"expert-hot.profile"
        invalid = Path(work)/"keep-this.txt"
        invalid.write_text("unrelated data\n")
        r = run("--check","--expert-profile-save",str(invalid))
        assert r.returncode and "invalid header" in r.stderr and invalid.read_text()=="unrelated data\n",r
        r = run("--check","--expert-profile",str(profile))
        assert r.returncode and "not a readable file" in r.stderr,r
        r = run("--check","--expert-residency","profile")
        assert r.returncode and "needs --expert-profile" in r.stderr,r
        r = run("--check","--expert-residency","other")
        assert r.returncode and "--expert-residency needs balanced or profile" in r.stderr,r
        r = run("--plan","--gpu-budget-mib","2048","--max-context","16","--expert-profile-save",str(profile))
        assert r.returncode==0 and not profile.exists(),r
        draft = Path(work)/"draft.gguf"
        draft_fixture(draft,wrong_vocab=True)
        r = run("--check","--dspark",str(draft))
        assert r.returncode != 0 and "vocabulary does not match" in r.stderr, r
        draft_fixture(draft)
        r = run("--plan","--gpu-budget-mib","2048,2048","--max-context","16","--dspark",str(draft))
        assert r.returncode == 0 and "DSpark GPU 1:" in r.stdout, r
        for iq2 in (22,16):
            fixture(parts,iq2=iq2)
            r = run("--plan","--gpu-budget-mib","2048,2048","--max-context","64","--prefill-batch","24",
                    "--prefill-experts","grouped")
            assert r.returncode==0 and r.stdout.count("expert_group_rows=16")==1 and "expert_group_rows=0" in r.stdout,r
        for kind,msg in (("magnitude-scales","UE8M0 scale"),("magnitude-recipe","operand recipe")):
            fixture(parts,magnitude="encoded",bad=kind)
            r=run("--check")
            assert r.returncode and msg in r.stderr,r
        basis=Path(work)/"model.rht256"
        fixture(parts,magnitude="encoded",head_dim=128,iq2=True,basis=basis)
        r=run("--check")
        assert r.returncode and "--rht-basis" in r.stderr,r
        r=run("--check","--rht-basis",str(basis))
        assert r.returncode==0 and "Magnitude MXFP8 + RHT256" in r.stdout,r
        r=run("--plan","--gpu-budget-mib","2048,2048","--max-context","16","--rht-basis",str(basis),
              "--prefill-batch","4","--prefill-mxfp8","grouped","--prefill-experts","grouped")
        assert r.returncode==0 and "mxfp8_ffn=256" in r.stdout and "expert_group_rows=4" in r.stdout,r
        r=run("--check","--rht-basis",str(basis),"--prefill-mxfp8","grouped")
        assert r.returncode and "--prefill-mxfp8" in r.stderr,r
        lines=basis.read_text().splitlines()
        basis.write_text("\n".join(lines[:-1])+"\n")
        r=run("--check","--rht-basis",str(basis))
        assert r.returncode and "missing RHT256 sign record" in r.stderr,r
        basis.write_text(basis.read_text().replace(lines[1].split()[1],"0"*16))
        r=run("--check","--rht-basis",str(basis))
        assert r.returncode and "different weights" in r.stderr,r

        fixture(parts,magnitude="encoded",head_dim=128,iq2=True,basis=basis,context=1056)
        plan=["--plan","--gpu-budget-mib","2048,2048","--max-context","1056","--rht-basis",str(basis),
              "--prefill-attention","batched","--prefill-experts","grouped","--prefill-mxfp8","grouped"]
        taken=[run(*plan,"--prefill-batch",str(width)) for width in (32,512)]
        assert all(r.returncode==0 for r in taken),taken
        scratch=lambda r:[float(line.split(" batch=")[1].split()[0]) for line in r.stdout.splitlines()
                          if line.startswith("GPU ")]
        assert len(scratch(taken[0]))==2 and all(b>a for a,b in zip(*map(scratch,taken))),taken

        fixture(parts)
        if args.gpu:
            trace = Path(work)/"trace.txt"
            ids = "1,2,3,4,5,6,1,2"
            commands = f"GEN 0 {ids}\nGEN 0 {ids},3\nWRAP\nGEN 0 {ids},3\nGEN 3 {ids}\n"
            r = run("--serve","--trace",str(trace),"--max-context","16",input=commands,
                    env={**os.environ,"CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_VISIBLE_DEVICES":"0,1"})
            assert r.returncode == 0 and r.stdout.count("DONE ") == 4 and "ERR " not in r.stdout, r
            assert sum(line.startswith("VRAM ") for line in r.stdout.splitlines()) == 2, r
            done = [line.split() for line in r.stdout.splitlines() if line.startswith("DONE ")]
            assert [int(t[8]) for t in done] == [0,8,0,8], done
            assert int(done[-1][1]) == 3, done
            rows = trace.read_text().splitlines()
            assert any(line.startswith("route 8 1 ") for line in rows)
            logits = [list(map(float,row.split()[1:])) for row in rows if row.startswith("logits ")]
            assert len(logits) == 4 and all(map(math.isfinite,logits[0])) and logits[1] == logits[2], logits
            expected = reference(weights,[1,2,3,4,5,6,1,2,3])
            assert max(abs(a-b) for a,b in zip(logits[1],expected)) < 5e-5, (logits[1], expected)
            bin_logits = Path(work)/"logits.bin"
            args_gpu = dict(env={**os.environ,"CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_VISIBLE_DEVICES":"0,1",
                                 "MAYA_ERGO_TG_PROFILE_EVERY":"0"})
            baseline = run("--serve","--max-context","16","--logits-out",str(bin_logits),
                           input=f"GEN 6 {ids}\nWRAP\nGEN 6 {ids} temperature=0.85 seed=467\n",**args_gpu)
            assert baseline.returncode == 0 and "ERR " not in baseline.stdout, baseline
            assert bin_logits.stat().st_size == 2*8*4
            tokens = [int(line[2:]) for line in baseline.stdout.splitlines() if line.startswith("T ")]
            assert len(tokens)==12, baseline
            draft_fixture(draft,preferred=tokens[1])
            drafted_logits = Path(work)/"drafted-logits.bin"
            tested = run("--serve","--max-context","16","--dspark",str(draft),"--draft-max","4",
                         "--logits-out",str(drafted_logits),
                         input=f"GEN 6 {ids}\nWRAP\nGEN 6 {ids} temperature=0.85 seed=467\n",**args_gpu)
            assert tested.returncode == 0 and "ERR " not in tested.stdout, tested
            assert tokens==[int(line[2:]) for line in tested.stdout.splitlines() if line.startswith("T ")],tested
            assert drafted_logits.read_bytes() == bin_logits.read_bytes()
            drafts = [line.split() for line in tested.stdout.splitlines() if line.startswith("DONE ")]
            assert int(drafts[0][6])>=1 and int(drafts[0][7])>0,drafts
            no_draft = run("--serve","--max-context","16","--dspark",str(draft),"--draft-min-confidence","1",
                           input=f"GEN 6 {ids}\n",**args_gpu)
            assert no_draft.returncode == 0 and "ERR " not in no_draft.stdout, no_draft
            assert tokens[:6]==[int(line[2:]) for line in no_draft.stdout.splitlines() if line.startswith("T ")]
            assert all(int(line.split()[7])==0 for line in no_draft.stdout.splitlines() if line.startswith("DONE "))

            # Batch width 4 exceeds the toy SWA window 3. Check wrap, extended reuse, reset,
            # and all logits across both SWA and global layers against token-by-token execution.
            extra = f"GEN 0 {ids},3,4,5,6,2\nGEN 0 {ids},3,4,5,6,2,1,2\nWRAP\nGEN 0 {ids},3,4,5,6,2,1,2\n"
            for input_ in (commands, extra):
                t = run("--serve","--max-context","16","--logits-out",str(bin_logits), input=input_,**args_gpu)
                b = run("--serve","--max-context","16","--logits-out",str(drafted_logits),"--prefill-batch","4",
                        input=input_,**args_gpu)
                assert t.returncode == b.returncode == 0 and "ERR " not in t.stdout+b.stdout,(t,b)
                assert bin_logits.read_bytes() == drafted_logits.read_bytes(),(t,b)
                assert ([int(row.split()[8]) for row in t.stdout.splitlines() if row.startswith("DONE ")] ==
                        [int(row.split()[8]) for row in b.stdout.splitlines() if row.startswith("DONE ")]),(t,b)

            # Seeded sampling must consume the same draws after speculative rejection.
            verify_trace = Path(work)/"verify.trace"
            cont_greedy = ids+","+",".join(map(str,tokens[:6]))+",6,3"
            cont_sampled = ids+","+",".join(map(str,tokens[6:]))+",6,3"
            verify_input = (f"GEN 6 {ids}\nGEN 0 {cont_greedy}\nWRAP\nGEN 6 {ids} temperature=0.85 seed=467\n"
                            f"GEN 0 {cont_sampled}\nWRAP\nGEN 0 {cont_sampled}\n")
            b = run("--serve","--max-context","16","--logits-out",str(drafted_logits),"--prefill-batch","4",
                    "--dspark",str(draft),"--draft-verify","batch","--draft-max","4","--trace",str(verify_trace),
                    input=verify_input,**args_gpu)
            assert b.returncode == 0 and "ERR " not in b.stdout,b
            assert tokens == [int(line[2:]) for line in b.stdout.splitlines() if line.startswith("T ")],b
            generated = [list(map(float,row.split()[1:])) for row in verify_trace.read_text().splitlines() if row.startswith("logits ")]
            replay = run("--serve","--max-context","16","--logits-out",str(bin_logits),
                         input=verify_input,**args_gpu)
            assert replay.returncode == 0 and "ERR " not in replay.stdout,replay
            assert bin_logits.read_bytes() == drafted_logits.read_bytes(),generated
            assert [int(row.split()[8]) for row in b.stdout.splitlines() if row.startswith("DONE ")] == [0,14,0,14,0],b
            assert any(row.startswith("verify ") for row in verify_trace.read_text().splitlines()),b

            train = f"GEN 6 {ids}\n"
            b = run("--serve","--max-context","16","--prefill-batch","4","--expert-profile-save",str(profile),
                    "--logits-out",str(bin_logits),input=train,**args_gpu)
            assert b.returncode==0 and "ERR " not in b.stdout and "expert_profile=off expert_learning=1" in b.stdout,b
            data = profile.read_bytes()
            assert not list(Path(work).glob("expert-hot.profile.tmp-*"))
            fields = data.split()
            assert fields[0]==b"maya-ergo-experts-v1" and fields[2:4]==[b"2",b"4"],fields
            assert sum(map(int,fields[4:12]))==16 and sum(map(int,fields[12:]))==12,fields
            t = run("--serve","--max-context","16","--prefill-batch","4","--expert-profile",str(profile),
                    "--logits-out",str(drafted_logits),input=train,**args_gpu)
            assert t.returncode==0 and "ERR " not in t.stdout and "expert_profile=loaded expert_learning=0" in t.stdout,t
            assert bin_logits.read_bytes()==drafted_logits.read_bytes() and profile.read_bytes()==data,t
            b = run("--serve","--max-context","16","--prefill-batch","4","--expert-profile-save",str(profile),
                    input=train,**args_gpu)
            assert b.returncode==0 and "ERR " not in b.stdout and "expert_profile=loaded expert_learning=1" in b.stdout,b
            assert list(map(int,profile.read_bytes().split()[4:]))==[2*int(f) for f in fields[4:]],b
            r = run("--plan","--gpu-budget-mib","2048","--max-context","16","--expert-profile",str(profile))
            assert r.returncode==0 and "prefill replay" in r.stdout and "decode replay" in r.stdout,r

            # Force each verification outcome deterministically, right over a ring wrap.
            fixture(parts,constant_output=0.)
            r = run("--check","--expert-profile",str(profile))
            assert r.returncode and "belongs to another model" in r.stderr,r
            for kind,preferred,opts in (("accept",0,""),("reject",1,""),
                                        ("partial",0," think_end=1 think_budget=2")):
                draft_fixture(draft,preferred=preferred)
                learned = Path(work)/f"verify-{kind}.profile"
                b = run("--serve","--max-context","16","--prefill-batch","4","--dspark",str(draft),
                        "--draft-verify","batch","--trace",str(verify_trace),"--expert-profile-save",str(learned),
                        input=f"GEN 6 {ids}{opts}\n",**args_gpu)
                assert b.returncode == 0 and "ERR " not in b.stdout,b
                out = [int(line[2:]) for line in b.stdout.splitlines() if line.startswith("T ")]
                assert out == ([0,0,1,0,0,0] if kind=="partial" else [0]*6),(kind,out)
                verifies = [tuple(map(int,row.split()[2:])) for row in verify_trace.read_text().splitlines()
                            if row.startswith("verify ")]
                assert verifies,(kind,b)
                n,k = verifies[0]
                assert ((k==n) if kind=="accept" else (k==1) if kind=="reject" else (1<k<n)),(kind,verifies)
                counts = learned.read_bytes().split()[4:]
                assert sum(map(int,counts[:8]))==16 and sum(map(int,counts[8:]))==12,(kind,counts)

            fixture(parts,head_dim=128)
            modes = ("reference","batched","batched","reference","reference")
            b = run("--serve","--max-context","16","--prefill-batch","4","--prefill-attention","batched",
                    "--logits-out",str(bin_logits),
                    input="".join(f"GEN 0 {ids} prefill_attention={mode}\n" for mode in modes),**args_gpu)
            assert b.returncode == 0 and "ERR " not in b.stdout,b
            assert [int(r.split()[8]) for r in b.stdout.splitlines() if r.startswith("DONE ")] == [0,0,8,0,8],b
            outputs = list(struct.iter_unpack("<8f",bin_logits.read_bytes()))
            assert len(outputs)==5 and outputs[0]==outputs[-1] and outputs[1]==outputs[2],outputs
            assert all(row==outputs[0] and all(map(math.isfinite,row)) for row in outputs),outputs

            # Both global and wrapping SWA layers. Check a short prompt, a full pair,
            # two consecutive pairs, a tail, mixed-mode prefix reuse and decode.
            for mode in ("reference","batched"):
                long_ids = (ids+","+ids+",3").split(",")
                cases = ((7,True,0),(8,True,0),(16,True,0),(17,True,0),(8,True,0),(16,False,0),(17,False,3))
                commands = "".join(("WRAP\n" if reset else "")+
                    f"GEN {n} "+",".join(long_ids[:count])+f" prefill_pipeline={depth}\n"
                    for depth in (1,2) for count,reset,n in cases)
                b = run("--serve","--max-context","24","--prefill-batch","4","--prefill-attention",mode,
                        "--prefill-pipeline","2","--logits-out",str(bin_logits),input=commands,**args_gpu)
                rows = b.stdout.splitlines()
                assert b.returncode == 0 and "ERR " not in b.stdout and "prefill_pipeline=2" in b.stdout,b
                expected_reuse = [0,0,0,0,0,8,16]
                assert [int(r.split()[8]) for r in rows if r.startswith("DONE ")] == expected_reuse*2,b
                assert [r.split("=")[1] for r in rows if r.startswith("PP_PIPELINE ")] == ["0","1","2","2","1","1","0"],b
                output = bin_logits.read_bytes()
                half = len(cases)*8*4
                assert len(output)==2*half and output[:half]==output[half:],b
                emitted = [r for r in rows if r.startswith("T ")]
                assert emitted[:3]==emitted[3:] and len(emitted)==6,b
                b = run("--serve","--max-context","16","--prefill-batch","4","--prefill-pipeline","2",
                        "--trace",str(trace),input=f"GEN 0 {ids}\n",**args_gpu)
                assert b.returncode == 0 and "prefill_pipeline=1" in b.stdout and "PP_PIPELINE" not in b.stdout,b

            commands = (f"GEN 0 {ids} prefill_pipeline=1\nGEN 0 {ids},{ids} prefill_pipeline=2\n"
                        f"WRAP\nGEN 0 {ids},{ids} prefill_pipeline=1\n")
            b = run("--serve","--max-context","16","--prefill-batch","4","--prefill-pipeline","2",
                    "--logits-out",str(bin_logits),input=commands,**args_gpu)
            assert b.returncode == 0 and "ERR " not in b.stdout,b
            assert [int(r.split()[8]) for r in b.stdout.splitlines() if r.startswith("DONE ")] == [0,8,0],b
            assert "PP_PIPELINE pairs=1" in b.stdout,b
            output = bin_logits.read_bytes()
            assert len(output)==3*8*4 and output[8*4:2*8*4]==output[2*8*4:],b
            in_ids = (ids+",")*5+ids
            commands = (f"GEN 0 {in_ids} prefill_experts=reference\n"
                        f"WRAP\nGEN 0 {in_ids} prefill_experts=grouped\n"
                        f"GEN 0 {in_ids},3 prefill_experts=reference\n"
                        f"WRAP\nGEN 0 {in_ids},3 prefill_experts=reference\n"
                        f"WRAP\nGEN 3 {in_ids} prefill_experts=grouped\n"
                        f"WRAP\nGEN 3 {in_ids} prefill_experts=reference decode_expert_up=reference\n")
            for iq2 in (22,16):
                fixture(parts,head_dim=128,iq2=iq2)
                b = run("--serve","--max-context","64","--prefill-batch","24","--prefill-attention","batched",
                        "--prefill-experts","grouped","--prefill-pipeline","2","--logits-out",str(bin_logits),
                        input=commands,**args_gpu)
                assert b.returncode==0 and "ERR " not in b.stdout,b
                rows=b.stdout.splitlines()
                assert any("pp_group_rows=96" in row.split() for row in rows if row.startswith("STAT ")),b
                assert "tg_gpu1_h2d_mib=" in b.stdout and "pp_gpu1_uploads=" in b.stdout,b
                final = [dict(word.split("=") for word in rows[i-1].split()[1:])
                         for i,line in enumerate(rows) if line.startswith("DONE ")]
                assert [int(f["decode_up_reused"]) for f in final[-2:]] == [3,0],final
                assert [int(r.split()[8]) for r in rows if r.startswith("DONE ")]==[0,0,48,0,0,0],b
                output=bin_logits.read_bytes()
                assert len(output)==6*8*4,b
                for i in range(0,len(output),2*8*4):
                    assert output[i:i+8*4]==output[i+8*4:i+16*4],b
                emitted = [r for r in rows if r.startswith("T ")]
                assert len(emitted)==6 and emitted[:3]==emitted[3:],b
            outputs=[]
            for kind in ("encoded","gold"):
                fixture(parts,magnitude=kind)
                r=run("--serve","--max-context","16","--prefill-batch","4","--logits-out",str(bin_logits),
                      input=f"GEN 3 {ids}\n",**args_gpu)
                assert r.returncode==0 and "ERR " not in r.stdout,r
                emits=[s for s in r.stdout.splitlines() if s.startswith("T ")]
                outputs.append((emits,list(struct.unpack("<8f",bin_logits.read_bytes()))))
            assert outputs[0][0]==outputs[1][0] and len(outputs[0][0])==3,outputs
            assert all(math.isclose(a,b,abs_tol=1e-4,rel_tol=1e-4) for a,b in zip(outputs[0][1],outputs[1][1])),outputs

            # Real IQ2_XXS blocks with distinct up/down sign masks, packed and
            # split QKV, both attention modes, and a 5+3-row split/tail.
            fixture(parts,magnitude="encoded",head_dim=128,iq2=True,basis=basis)
            learned = Path(work)/"rht-profile.txt"
            split_trace = Path(work)/"tg-split.txt"
            ids17=ids+","+ids+",2"
            commands = "".join(
                f"WRAP\nGEN 2 {ids17} prefill_experts={e} prefill_mxfp8={m} prefill_pipeline={pipe} decode_expert_up={up}\n"
                for e,m,pipe,up in (("reference","reference",1,"reference"),("grouped","reference",1,"reuse"),
                                    ("reference","grouped",1,"reuse"),("grouped","grouped",2,"reuse")))
            r=run("--serve","--rht-basis",str(basis),"--max-context","32","--prefill-batch","5",
                  "--prefill-attention","batched","--prefill-experts","grouped","--prefill-mxfp8","grouped",
                  "--prefill-pipeline","2","--expert-profile-save",str(learned),"--logits-out",str(bin_logits),
                  "--tg-split-record",str(split_trace),
                  input=commands,env={**args_gpu["env"],"MAYA_ERGO_TG_PROFILE_EVERY":"1"})
            assert r.returncode==0 and "ERR " not in r.stdout and "PP_PIPELINE pairs=1" in r.stdout,r
            assert "expert_learning=1" in r.stdout and "prefill_pipeline=2" in r.stdout,r
            assert "experts=4 routed_experts=4 mxfp8=1 rht256=1" in r.stdout,r
            rows=r.stdout.splitlines()
            assert any(line.startswith("PP 10 17 ") and "pp_pipeline_pairs=1" in line
                       and "pp_mxfp8_batches=4" in line for line in rows),r
            final=[dict(word.split("=") for word in rows[i-1].split()[1:])
                   for i,line in enumerate(rows) if line.startswith("DONE ")]
            assert [int(f["pp_mxfp8_batches"]) for f in final]==[0,0,8,8],final
            assert [int(f["pp_group_rows"]) for f in final]==[0,34,0,34],final
            assert [int(f["decode_up_reused"]) for f in final]==[0,2,2,2],final
            for f in final:
                for gpu in (0,1):
                    assert f[f"tg_gpu{gpu}_sample_tokens"]=="2",f
                    assert float(f[f"tg_gpu{gpu}_cuda_attention_ms"])>0,f
                    assert float(f[f"tg_gpu{gpu}_cuda_qkv_ms"])>0,f
                    assert float(f[f"tg_gpu{gpu}_cuda_attention_kv_ms"])>0,f
                    assert float(f[f"tg_gpu{gpu}_cuda_h2d_ms"])==0,f  # toy weights fit in VRAM
                assert float(f["tg_gpu0_cuda_lm_head_ms"])==0,f
                assert float(f["tg_gpu1_cuda_lm_head_ms"])>0,f
                assert float(f["tg_gpu1_cuda_experts_ms"])>0,f
            out=list(struct.iter_unpack("<8f",bin_logits.read_bytes()))
            assert len(out)==4 and all(row==out[0] and all(map(math.isfinite,row)) for row in out),out
            advice=["--plan","--gpu-budget-mib","2048,2048","--max-context","32","--rht-basis",str(basis),
                    "--tg-split-profile",str(split_trace)]
            s=run(*advice)
            assert s.returncode==0 and "TG split baseline 1,1" in s.stdout and "TG split best 1,1" in s.stdout,s
            advice[4]="31"
            s=run(*advice)
            assert s.returncode and "does not match model, context" in s.stderr,s
            emitted=[line for line in rows if line.startswith("T ")]
            assert len(emitted)==8 and all(emitted[i:i+2]==emitted[:2] for i in range(0,8,2)),r
            counts=list(map(int,learned.read_bytes().split()[4:]))
            assert sum(counts[:8])==4*17*2 and sum(counts[8:])==4*2*2,counts
            d=run("--serve","--rht-basis",str(basis),"--max-context","32","--prefill-batch","5",
                  "--expert-profile-save",str(learned),"--logits-out",str(bin_logits),
                  "--tg-split-profile",str(split_trace),
                  input=f"GEN 2 {ids17}\n",**args_gpu)
            assert d.returncode==0 and "expert_profile=loaded expert_learning=1" in d.stdout,d
            assert "Ergo TG auto split=1,1 (saved calibration)" in d.stdout,d
            assert "tg_gpu0_sample_tokens" not in d.stdout,d
            assert list(struct.iter_unpack("<8f",bin_logits.read_bytes()))==out[:1],d
            d=run("--serve","--rht-basis",str(basis),"--max-context","32","--layer-split","1,1",
                  "--tg-split-profile",str(split_trace.with_suffix(".missing")),input=f"GEN 1 {ids17}\n",**args_gpu)
            assert d.returncode==0 and "ERR " not in d.stdout and "calibration skipped" not in d.stdout,d
            d=run("--serve","--rht-basis",str(basis),"--max-context","32",
                  "--tg-split-profile",str(split_trace.with_suffix(".missing")),input=f"GEN 1 {ids17}\n",**args_gpu)
            assert d.returncode==0 and "Ergo TG calibration skipped" in d.stdout and "ERR " not in d.stdout,d

            # Two real 512-row chunks, followed by a tail. This covers both
            # scratch and pipeline handoff, with a SWA ring much smaller than the batch.
            fixture(parts,magnitude="encoded",head_dim=128,iq2=True,basis=basis,context=1056)
            large=",".join(str((j*3+j//7)%7) for j in range(1027))
            modes=["--serve","--max-context","1056","--rht-basis",str(basis),
                   "--prefill-attention","batched","--prefill-experts","grouped","--prefill-mxfp8","grouped"]
            r=run(*modes,"--prefill-batch","512","--prefill-pipeline","2","--logits-out",str(bin_logits),
                  input=f"GEN 0 {large} prefill_pipeline=1\nWRAP\nGEN 0 {large}\n",**args_gpu)
            assert r.returncode==0 and "ERR " not in r.stdout,r
            assert "PP 512 1027" in r.stdout and "PP 1024 1027" in r.stdout and "PP_PIPELINE pairs=1" in r.stdout,r
            a,b=list(struct.iter_unpack("<8f",bin_logits.read_bytes()))
            assert a==b and all(map(math.isfinite,a)),(a,b)
            r=run(*modes,"--prefill-batch","32","--prefill-pipeline","1","--logits-out",str(bin_logits),
                  input=f"GEN 0 {large}\n",**args_gpu)
            assert r.returncode==0 and "ERR " not in r.stdout,r
            assert list(struct.iter_unpack("<8f",bin_logits.read_bytes()))==[a],r

            # Causal, partial and wrapped tiles with a nonempty committed prefix.
            r=run(*modes,"--prefill-batch","32","--prefill-pipeline","8","--logits-out",str(bin_logits),
                  input="".join(f"WRAP\nGEN 0 {large} prefill_attention={mode}\n"
                                for mode in ("global-batched","batched","tiled")),**args_gpu)
            assert r.returncode==0 and "ERR " not in r.stdout,r
            legacy,window,tile=struct.iter_unpack("<8f",bin_logits.read_bytes())
            assert legacy==window==a,(legacy,window,a)
            assert all(math.isclose(x,y,abs_tol=1e-4,rel_tol=1e-4) for x,y in zip(window,tile)),(window,tile)

            # With DSpark, both projection paths must feed the same captured
            # layer inputs into the draft ring, not only produce the same target logits.
            draft_fixture(draft,width=256,context_sensitive=True)
            half=",".join(large.split(",")[:512])
            r=run(*modes,"--prefill-batch","512","--dspark",str(draft),"--draft-verify","batch",
                  "--trace",str(verify_trace),"--logits-out",str(bin_logits),
                  input=f"GEN 3 {half}\nWRAP\nGEN 3 {half} prefill_mxfp8=reference\n",**args_gpu)
            assert r.returncode==0 and "ERR " not in r.stdout,r
            rows=verify_trace.read_text().splitlines()
            proposals=[line for line in rows if line.startswith("draft ")]
            assert proposals and len(proposals)%2==0 and proposals[:len(proposals)//2]==proposals[len(proposals)//2:],proposals
            a,b=list(struct.iter_unpack("<8f",bin_logits.read_bytes()))
            assert a==b and all(map(math.isfinite,a)),r

            fused=[]
            for split, tiled in (("0","0"),("1024","0"),("1024","1024")):
                r=run(*modes,"--prefill-batch","512","--layer-split","1,1","--logits-out",str(bin_logits),
                      input=f"GEN 3 {large}\n",env={**args_gpu["env"],"MAYA_ERGO_TG_KV_SPLIT_MIN":split,
                                                    "MAYA_ERGO_TG_KV_TILE_MIN":tiled})
                assert r.returncode==0 and "ERR " not in r.stdout,r
                rows=r.stdout.splitlines()
                stat=dict(field.split("=") for field in next(
                    row for row in reversed(rows) if row.startswith("STAT ")).split()[1:])
                assert int(stat["tg_gpu0_kv_split"])==int(stat["tg_gpu0_kv_tiled"])==0,stat
                assert int(stat["tg_gpu1_kv_split"])==(3 if split=="1024" and tiled=="0" else 0),stat
                assert int(stat["tg_gpu1_kv_tiled"])==(3 if tiled=="1024" else 0),stat
                fused.append(([row for row in rows if row.startswith("T ")],struct.unpack("<8f",bin_logits.read_bytes())))
            assert fused[0][0]==fused[1][0]==fused[2][0] and len(fused[0][0])==3,fused
            assert fused[0][1]==fused[1][1],fused
            assert all(math.isclose(a,b,abs_tol=1e-5,rel_tol=1e-5) for a,b in zip(fused[0][1],fused[2][1])),fused

            # Compact has unequal router widths and may mix IQ2_XXS with Q2_K.
            compact_ids="1,2,3,4,5,6,1,2,3"
            compact_weights=fixture(parts,compact=(0,4,7))
            compact_args_gpu={**args_gpu,"env":{**args_gpu["env"],"MAYA_ERGO_TG_PROFILE_EVERY":"1"}}
            compact_trace=Path(work)/"compact-trace.txt"
            compare=["--serve","--max-context","16","--layer-split","2,1","--logits-out",str(bin_logits)]
            for batch in ("1","4"):
                r=run(*compare,"--prefill-batch",batch,"--trace",str(compact_trace),
                      input=f"GEN 0 {compact_ids}\n",**compact_args_gpu)
                assert r.returncode==0 and "ERR " not in r.stdout,r
                expected=reference(compact_weights,list(map(int,compact_ids.split(","))))
                actual=struct.unpack("<8f",bin_logits.read_bytes())
                assert max(abs(a-b) for a,b in zip(actual,expected)) < 5e-5,(actual,expected)
                routes=[line.split() for line in compact_trace.read_text().splitlines() if line.startswith("route ")]
                assert len(routes)==18 and all(int(e.split(":")[0]) < (4 if row[2]=="1" else 7)
                                               for row in routes for e in row[3:]),routes
            fixture(parts,compact=(0,4,7),head_dim=128,iq2=16,mixed_q2=True)
            learned_compact=Path(work)/"compact-hot.txt"
            split_compact=Path(work)/"compact-split.txt"
            r=run(*compare,"--prefill-batch","4","--prefill-experts","grouped","--expert-profile-save",str(learned_compact),
                  "--tg-split-record",str(split_compact),input=f"GEN 2 {compact_ids}\n",**compact_args_gpu)
            assert r.returncode==0 and "ERR " not in r.stdout and "routed_experts=11" in r.stdout,r
            assert all(map(math.isfinite,struct.unpack("<8f",bin_logits.read_bytes()))),r
            s=run("--plan","--gpu-budget-mib","2048,2048","--max-context","16","--layer-split","2,1",
                  "--expert-profile",str(learned_compact),"--expert-residency","profile","--tg-split-profile",str(split_compact))
            assert s.returncode==0 and "TG split baseline 2,1" in s.stdout,s
            f=split_compact.read_text().splitlines()
            row=f[6].split()
            assert len(row)==6 and row[:2]==["-1","-1"],row
            row[2]="4"  # within the maximum but invalid for the first routed layer
            f[6]=" ".join(row)
            split_compact.write_text("\n".join(f)+"\n")
            s=run("--plan","--gpu-budget-mib","2048,2048","--max-context","16","--tg-split-profile",str(split_compact))
            assert s.returncode and "invalid routed expert index" in s.stderr,s

            fixture(parts,compact=(0,8,11),head_dim=128,iq2=16,mixed_q2=True,
                    top_k=8,quant_projections=True)
            compact_prompt=",".join(str(1+i%6) for i in range(23))
            outputs=[]
            profiles=[]
            for enabled in ("0","1"):
                env={**args_gpu["env"],"MAYA_ERGO_GPU_ROUTER":enabled,
                     "MAYA_ERGO_PREFILL_PROJECTIONS":enabled}
                hot=Path(work)/f"resident-{enabled}.hot"
                routes=Path(work)/f"resident-{enabled}.routes"
                r=run("--serve","--max-context","32","--layer-split","2,1","--prefill-batch","10",
                      "--prefill-pipeline","2","--prefill-experts","grouped",
                      "--expert-profile-save",str(hot),"--tg-split-record",str(routes),
                      "--logits-out",str(bin_logits),input=f"GEN 3 {compact_prompt}\n",env=env)
                assert r.returncode==0 and "ERR " not in r.stdout,r
                rows=r.stdout.splitlines()
                stat=dict(field.split("=") for field in [s for s in rows if s.startswith("STAT ")][-1].split()[1:])
                assert int(stat["gpu_routed_layers"])==6*int(enabled),stat
                assert int(stat["pp_quant_batches"])==9*int(enabled),stat
                assert int(stat["pp_pipeline_pairs"])==1 and int(stat["expert_uploads"])==0,stat
                outputs.append(([s for s in rows if s.startswith("T ")],struct.unpack("<8f",bin_logits.read_bytes())))
                profiles.append((hot.read_bytes(),routes.read_text().splitlines()[6:]))
            assert outputs[0][0]==outputs[1][0] and len(outputs[0][0])==3,outputs
            assert all(math.isclose(a,b,abs_tol=1e-5,rel_tol=1e-5) for a,b in zip(outputs[0][1],outputs[1][1])),outputs
            assert profiles[0]==profiles[1],profiles

            # Compare the selected experts saved per layer, as well as output
            # logits. Small chunks exercise deep waves, leftovers and local KV commits.
            route_modes=[]
            for router,depth in (("0",2),("check",4),("1",6),("1",8)):
                hot=Path(work)/f"prompt-{router}-{depth}.profile"
                r=run("--serve","--max-context","32","--layer-split","2,1","--prefill-batch","2",
                      "--prefill-pipeline",str(depth),"--prefill-experts","grouped",
                      "--expert-profile-save",str(hot),"--logits-out",str(bin_logits),
                      input=f"GEN 3 {compact_prompt}\n",env={**args_gpu["env"],"MAYA_ERGO_PREFILL_GPU_ROUTER":router})
                assert r.returncode==0 and "ERR " not in r.stdout,r
                last=next(line for line in reversed(r.stdout.splitlines()) if line.startswith("STAT "))
                stat=dict(field.split("=") for field in last.split()[1:])
                assert int(stat["pp_device_routes"])==22*int(router!="0"),stat
                if router=="check":
                    assert int(stat["pp_route_checked"])==22*2*8 and int(stat["pp_route_id_diffs"])==0,stat
                route_modes.append((hot.read_bytes(),[line for line in r.stdout.splitlines() if line.startswith("T ")],
                                    struct.unpack("<8f",bin_logits.read_bytes())))
            # Selecting a different prompt router rebuilds a cached prefix. GPU
            # prompt routing also works when decode uses the CPU router.
            r=run("--serve","--max-context","32","--prefill-batch","2","--prefill-experts","grouped",
                  input=f"GEN 0 {compact_prompt}\nGEN 0 {compact_prompt} prefill_experts=reference\n",
                  env={**args_gpu["env"],"MAYA_ERGO_PREFILL_GPU_ROUTER":"1","MAYA_ERGO_GPU_ROUTER":"0"})
            assert r.returncode==0 and "ERR " not in r.stdout,r
            assert [int(s.split()[8]) for s in r.stdout.splitlines() if s.startswith("DONE ")]==[0,0],r
            prompt_stats=[dict(f.split("=") for f in s.split()[1:]) for s in r.stdout.splitlines() if s.startswith("STAT ")]
            assert [int(s["pp_device_routes"]) for s in prompt_stats]==[22,0],r
            for hot,tokens,logits in route_modes[1:]:
                assert (hot,tokens)==route_modes[0][:2],route_modes
                assert all(math.isclose(x,y,abs_tol=1e-5,rel_tol=1e-5)
                           for x,y in zip(logits,route_modes[0][2])),route_modes

            env={**args_gpu["env"],"MAYA_ERGO_GPU_ROUTER":"1","MAYA_ERGO_PREFILL_PROJECTIONS":"1"}
            decode_modes=("--serve","--max-context","32","--layer-split","2,1","--prefill-batch","10",
                          "--prefill-pipeline","2","--prefill-experts","grouped","--logits-out",str(bin_logits))
            base_vram=0
            for graph, remote, graphs, remotes in (("1","",6,0),("0","0:2",0,3),("1","0:2",3,3)):
                r=run(*decode_modes,input=f"GEN 3 {compact_prompt}\n",
                      env={**env,"MAYA_ERGO_TG_GRAPHS":graph,"MAYA_ERGO_TG_SHARED_FFN":remote})
                assert r.returncode==0 and "ERR " not in r.stdout,r
                rows=r.stdout.splitlines()
                stat=dict(field.split("=") for field in next(
                    row for row in reversed(rows) if row.startswith("STAT ")).split()[1:])
                assert sum(int(stat[f"tg_gpu{i}_graph_layers"]) for i in (0,1))==graphs,stat
                assert int(stat["tg_gpu0_shared_ffn_layers"])==0 and int(stat["tg_gpu1_shared_ffn_layers"])==remotes,stat
                tokens=[s for s in rows if s.startswith("T ")]
                assert (tokens,struct.unpack("<8f",bin_logits.read_bytes()))==outputs[1],r
                vram=dict(field.split("=") for field in next(
                    row for row in rows if row.startswith("VRAM dev=0 ")).split()[1:])
                weights=int(vram["weights"])
                if remote:
                    assert 0<base_vram<weights,vram
                else:
                    base_vram=weights
            r=run(*decode_modes,input="",env={**env,"MAYA_ERGO_TG_SHARED_FFN":"1:2"})
            assert r.returncode and "needs GPU-routed MoE layers on other GPUs" in r.stderr,r

            # The RHT down transform is after the squared ReLU, with a different
            # sign basis from up. The remote shared MXFP8 FFN uses unrotated x.
            fixture(parts,magnitude="encoded",basis=basis,head_dim=128,iq2=16,
                    compact=(0,64,64),top_k=8)
            rh=("--serve","--max-context","32","--prefill-batch","4","--rht-basis",str(basis),
                "--prefill-experts","grouped","--prefill-mxfp8","grouped","--logits-out",str(bin_logits))
            commands=f"GEN 5 {compact_prompt} temperature=0\n"
            def rht_run(options, env, modes=(), request=commands):
                r=run(*rh,*options,*modes,input=request,env=env)
                assert r.returncode==0 and "ERR " not in r.stdout,r
                lines=r.stdout.splitlines()
                stat=dict(f.split("=") for f in next(l for l in reversed(lines) if l.startswith("STAT ")).split()[1:])
                return (struct.unpack("<8f",bin_logits.read_bytes()),[l for l in lines if l.startswith("T ")]),stat
            def same_rht(actual, expected):
                assert actual[1]==expected[1] and len(actual[1])==5,(actual,expected)
                assert all(math.isclose(x,y,rel_tol=1e-5,abs_tol=1e-5)
                           for x,y in zip(actual[0],expected[0])),(actual,expected)
            host_env={**args_gpu["env"],"MAYA_ERGO_GPU_ROUTER":"0","MAYA_ERGO_PREFILL_GPU_ROUTER":"0",
                      "MAYA_ERGO_TG_GRAPHS":"0","MAYA_ERGO_TG_SHARED_FFN":""}
            gpu_env={**host_env,"MAYA_ERGO_GPU_ROUTER":"1"}
            full=("--layer-split","2,1")
            planner=("--plan","--gpu-budget-mib","2048,2048","--max-context","32","--rht-basis",str(basis),*full)
            helper={**gpu_env,"MAYA_ERGO_TG_SHARED_FFN":"0:2"}
            layout=run(*planner,env=helper)
            assert layout.returncode==0,layout
            card=next(line for line in layout.stdout.splitlines() if line.startswith("GPU 0 layers "))
            assert float(next(x.split("=")[1] for x in card.split() if x.startswith("shared_ffn=")))>0,card
            rejected=run(*planner,env={**helper,"MAYA_ERGO_GPU_ROUTER":"0"})
            assert rejected.returncode and "requires GPU routing" in rejected.stderr,rejected
            expected,_=rht_run(full,host_env)
            ref,_=rht_run(full,gpu_env,request=commands.rstrip()+" decode_expert_up=reference\n")
            for graph,remote in (("0",""),("1",""),("1","0:2")):
                out,stat=rht_run(full,{**gpu_env,"MAYA_ERGO_TG_GRAPHS":graph,"MAYA_ERGO_TG_SHARED_FFN":remote})
                same_rht(out,expected)
                assert out==ref,(out,ref)
                assert int(stat["gpu_routed_layers"])==10,stat
                assert int(stat["tg_gpu1_shared_ffn_layers"])==5*bool(remote),stat
                assert int(stat["tg_gpu0_graph_layers"])+int(stat["tg_gpu1_graph_layers"])==int(graph)*(10-5*bool(remote)),stat
            out,stat=rht_run(full,{**gpu_env,"MAYA_ERGO_PREFILL_GPU_ROUTER":"check"})
            same_rht(out,expected)
            assert int(stat["pp_route_checked"])>0 and int(stat["pp_route_id_diffs"])==0,stat

            # Reserve nearly all free memory on paper. This forces cache misses
            # in a small fixture without allocating VRAM to simulate a large model.
            single_env={**gpu_env,"CUDA_VISIBLE_DEVICES":"0","MAYA_ERGO_TG_GRAPHS":"1"}
            plan=run("--plan","--reserve-mib","0","--max-context","32","--prefill-batch","4",
                     "--prefill-experts","grouped","--prefill-mxfp8","grouped","--rht-basis",str(basis),env=single_env)
            assert plan.returncode==0,plan
            fields=dict(f.split("=") for f in plan.stdout.splitlines()[0].split() if "=" in f)
            reserve=int(float(fields["budget"])-sum(float(fields[k]) for k in ("fixed","KV","staging","batch"))-1)
            limited=("--reserve-mib",str(reserve),"--expert-cache-slots","8")
            profile_path=Path(work)/"limited-rht.hot"
            def record_rht(env):
                profile_path.unlink(missing_ok=True)
                answer,stats=rht_run(limited,env,("--expert-profile-save",str(profile_path)))
                return answer,stats,profile_path.read_bytes()
            cpu,_,cpu_profile=record_rht({**single_env,"MAYA_ERGO_GPU_ROUTER":"0"})
            by_gpu,stat,gpu_profile=record_rht(single_env)
            same_rht(by_gpu,cpu)
            assert cpu_profile==gpu_profile and int(stat["gpu_routed_layers"])==10,stat
            assert int(stat["tg_gpu0_graph_layers"])==10 and int(stat["expert_uploads"])>0,stat
            for graph in ("0","1"):
                changed,stats,trained=record_rht({**single_env,"MAYA_ERGO_TG_LOAD_OVERLAP":"1","MAYA_ERGO_TG_GRAPHS":graph})
                assert changed==by_gpu and trained==gpu_profile,(changed,by_gpu)
                assert int(stats["tg_gpu0_load_overlap_layers"])>0 and stats["expert_uploads"]==stat["expert_uploads"],stats
                assert int(stats["tg_gpu0_graph_layers"])==10*int(graph),stats
            small,stat=rht_run(("--reserve-mib",str(reserve),"--expert-cache-slots","7"),single_env)
            same_rht(small,cpu)
            assert int(stat["gpu_routed_layers"])==0 and int(stat["tg_gpu0_graph_layers"])==0,stat

            # A normalized IQ2 fixture with both routed layers on one device.
            # Saturate one layer's saved counts so the planner has a clear,
            # deterministic reason to move slots without changing the budget.
            fixture(parts,head_dim=128,iq2=True,context=4096,both_routed=True)
            placement_profile=Path(work)/"residency.profile"
            r=run("--serve","--max-context","16","--expert-profile-save",str(placement_profile),
                  input=f"GEN 2 {ids}\n",**args_gpu)
            assert r.returncode==0 and "ERR " not in r.stdout,r
            data=placement_profile.read_text().split()
            assert data[2:4]==["2","4"]
            placement_profile.write_text(" ".join([*data[:12],"1","1","1","1","100","90","80","70"])+"\n")
            # With the rewind rings this context still leaves room for partial residency.
            options=("--plan","--gpu-budget-mib","1027","--max-context","128",
                     "--expert-profile",str(placement_profile),"--expert-residency")
            balanced=run(*options,"balanced")
            ranked=run(*options,"profile")
            assert balanced.returncode==ranked.returncode==0,(balanced,ranked)
            assert balanced.stdout.splitlines()[0]==ranked.stdout.splitlines()[0],(balanced,ranked)
            line=next(l for l in ranked.stdout.splitlines() if l.startswith("Ergo residency GPU 0 "))
            fields=dict(w.split("=") for w in line.split()[4:])
            before,after=map(float,fields["decode_nonresident"].split("->"))
            assert int(fields["moved_slots"])>0 and after<before,line
            check_tail_rewind(parts,run,work,args_gpu)
            check_draft_fast_target(parts,run,work,args_gpu)
    print("Ergo GGUF check, planner" + (" and two-GPU CUDA serve" if args.gpu else "") + " passed")


if __name__ == "__main__":
    main()

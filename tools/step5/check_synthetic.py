"""Run a deterministic mixed SWA/CSA model and compare its logits with independent NumPy."""
from __future__ import annotations

import argparse
from pathlib import Path
import math
import struct
import subprocess
import tempfile

import gguf
import numpy as np


def fixture(file: Path, layers: int = 4, sidecar: Path | None = None, eos: int | None = None,
            dense_clamps: tuple[float, ...] = ()) -> dict:
    rng = np.random.default_rng(42)
    def writer(file):
        w = gguf.GGUFWriter(file, "step35")
        for key, n in {"block_count":layers+3,"embedding_length":32,"context_length":8192,
                       "feed_forward_length":64,"attention.head_count":4,"attention.head_count_kv":4,
                       "attention.key_length":192,"attention.value_length":192,"attention.sliding_window":512,
                       "rope.dimension_count":64,"rope.dimension_count_swa":192,
                       "nextn_predict_layers":3}.items():
            w.add_uint32("step35."+key,n)
        for key, v in {"attention.layer_norm_rms_epsilon":1e-5,"rope.freq_base":1e7,"rope.freq_base_swa":1e4}.items():
            w.add_float32("step35."+key,v)
        w.add_sliding_window_pattern([i != 3 for i in range(layers+3)])
        if dense_clamps:
            assert len(dense_clamps) == layers
            w.add_array("step35.swiglu_clamp_shexp", [*dense_clamps, 0.0, 0.0, 0.0])
        w.add_tokenizer_model("no_vocab")
        if eos is not None:
            w.add_eos_token_id(eos)
        return w

    w=writer(file)
    weights = {}

    def add(name,shape,constant=None):
        data = (rng.normal(0,.05,shape).astype(np.float32) if constant is None
                else np.full(shape,constant,dtype=np.float32))
        w.add_tensor(name,data)
        weights[name]=data

    add("token_embd.weight",(128,32))
    add("output.weight",(128,32))
    add("output_norm.weight",(32,),1)
    for i in range(layers+3):
        prefix=f"blk.{i}."
        for name,shape in {"attn_q.weight":(768,32),"attn_k.weight":(768,32),"attn_v.weight":(768,32),
                           "attn_gate.weight":(4,32),"attn_output.weight":(32,768),
                           "ffn_gate.weight":(64,32),"ffn_up.weight":(64,32),"ffn_down.weight":(32,64)}.items():
            add(prefix+name,shape)
        for name,size in [("attn_norm.weight",32),("attn_q_norm.weight",192),("attn_k_norm.weight",192),
                          ("ffn_norm.weight",32)]:
            add(prefix+name,(size,),1)
        if i==3:
            for name,end in [("q_proj",4096),("k_proj",256),("z_proj",256),("proj",16)]:
                add(prefix+f"indexer.{name}.weight",(end,32))
            add(prefix+"indexer.q_norm.weight",(256,),0)
            add(prefix+"indexer.k_norm.weight",(256,),1)
            add(prefix+"indexer.k_norm.bias",(256,),0)
            add(prefix+"attn_ssmax_s",(4,),0)
        if i>=layers:
            add(prefix+"nextn.eh_proj.weight",(32,64))
            add(prefix+"nextn.enorm.weight",(32,),1)
            add(prefix+"nextn.hnorm.weight",(32,),1)
    def save(w):
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    save(w)
    if sidecar is not None:
        d=writer(sidecar)
        for name,value in weights.items():
            if not name.startswith("blk.") or int(name.split(".")[1])>=layers:
                d.add_tensor(name,value)
        save(d)
    return weights


def target(w, ids, layers, q8=False, dense_clamps=(), q8_csa=None, bf16_boundaries=False):
    x=w["token_embd.weight"][ids].copy()
    positions=np.arange(len(ids),dtype=np.float32)
    def rms(t):
        return t/np.sqrt(np.mean(t*t,axis=-1,keepdims=True)+1e-5)
    def rotary(v,d,theta):
        ang=positions[:,None]*theta**(-np.arange(d//2,dtype=np.float32)/(d//2))
        a,b=v[...,:d//2].copy(),v[...,d//2:d].copy()
        v[...,:d//2]=a*np.cos(ang[:,None,:])-b*np.sin(ang[:,None,:])
        v[...,d//2:d]=b*np.cos(ang[:,None,:])+a*np.sin(ang[:,None,:])
        return v
    def bf16(v):
        x=np.ascontiguousarray(v,dtype=np.float32).view(np.uint32)
        return ((x+0x7fff+((x>>16)&1))&0xffff0000).view(np.float32)
    def kv(v,use_q8):
        if not use_q8:return v.astype(np.float16).astype(np.float32)
        d=v.reshape(*v.shape[:-1],-1,32)
        s=np.max(np.abs(d),axis=-1,keepdims=True)/127
        values=np.rint(d/np.where(s,s,1))*s.astype(np.float16)
        return values.reshape(v.shape)
    for i in range(layers):
        p=f"blk.{i}."
        z=bf16(rms(x)) if bf16_boundaries else rms(x)
        mat=lambda n,vec=None: (z if vec is None else vec)@w[p+n+".weight"].T
        d,theta=(64,1e7) if i==3 else (192,1e4)
        q=rotary(rms(mat("attn_q").reshape(-1,4,192)),d,theta)
        use_q8=q8 if q8_csa is None or i!=3 else q8_csa
        k=kv(rotary(rms(mat("attn_k").reshape(-1,4,192)),d,theta),use_q8)
        v=kv(mat("attn_v").reshape(-1,4,192),use_q8)
        score=np.einsum("qhd,khd->qhk",q,k)/math.sqrt(192)
        score=np.where(positions[:,None,None]>=positions[None,None,:],score,-np.inf)
        probability=np.exp(score-score.max(axis=-1,keepdims=True))
        probability/=probability.sum(axis=-1,keepdims=True)
        a=np.einsum("qhk,khd->qhd",probability,v)/(1+np.exp(-mat("attn_gate")))[:,:,None]
        x+=mat("attn_output",a.reshape(-1,768))
        z=bf16(rms(x)) if bf16_boundaries else rms(x)
        a=mat("ffn_gate")
        a=a/(1+np.exp(-a))
        b=mat("ffn_up")
        if dense_clamps and (limit:=dense_clamps[i])>0:
            a=np.minimum(a,limit)
            b=np.clip(b,-limit,limit)
        x+=mat("ffn_down",a*b)
    normed=bf16(rms(bf16(x[-1]))) if bf16_boundaries else rms(x[-1])
    return normed@w["output.weight"].T


def mtp_batches(stdout):
    assert "ERR " not in stdout,stdout
    batches=[];out=[];draft=[];stat={}
    for line in stdout.splitlines():
        if line.startswith("T "):out.append(line)
        if line.startswith("DRAFT "):draft.append(line)
        if line.startswith("STAT "):stat=dict(kv.split("=",1) for kv in line.split()[1:])
        if line.startswith("DONE "):
            batches.append((out,draft,stat,line.split()));out=[];draft=[];stat={}
    return batches


def check_mtp_prefill(args, folder):
    args=[*args,"--chunk","128"]
    ids=lambda n: [1+i%60 for i in range(n)]
    csv=lambda seq: ",".join(map(str,seq))
    modes=("mtp_prefill=0", "mtp_prefill=1 pipeline=0", "mtp_prefill=1 pipeline=1")
    frames=[]
    commands=[]
    for length in (511,512,513,640,1025):
        for mode in modes:
            commands.extend([f"GEN 12 trace_draft=1 {mode} "+csv(ids(length)),"WRAP"])
            frames.append((length,0))
    # Exact prefix extension from a prefill that intentionally skipped old cache rows.
    for mode in modes:
        commands.extend([f"GEN 0 {mode} "+csv(ids(640)),
                         f"GEN 12 trace_draft=1 {mode} "+csv(ids(777)),"WRAP"])
        frames.extend([(640,0),(777,640)])
    # The skipped and retained parts can both include external image embeddings.
    image=folder/"prefill-embeddings.bin"
    image.write_bytes((struct.pack("<5i",0x31455653,1,1,1,32)+np.linspace(-.2,.2,32,dtype="<f4").tobytes())*2)
    media=ids(666);media[21]=media[588]=-1
    for mode in modes:
        commands.extend([f"GENI 12 trace_draft=1 {mode} {image} "+csv(media),"WRAP"])
        frames.append((666,0))
    p=subprocess.run(args,input="\n".join([*commands,"QUIT"])+"\n",text=True,capture_output=True,check=True)
    batches=mtp_batches(p.stdout)
    assert len(batches)==len(frames),p.stdout
    for (length,reuse),(out,draft,stat,done) in zip(frames,batches):
        assert int(done[2])==length and int(done[8])==reuse,done
        assert int(stat["mtp_prefill_rows"])<=length-reuse,stat
        if int(done[1]):assert out and draft,(out,draft,done)
    def outputs(i):return batches[i][:2]
    for offset in range(0,15,3):
        assert outputs(offset)==outputs(offset+1)==outputs(offset+2),(frames[offset],batches[offset:offset+3])
    assert outputs(16)==outputs(18)==outputs(20),batches[15:21]
    assert outputs(21)==outputs(22)==outputs(23),batches[21:]
    assert [int(batches[12+i][2]["mtp_prefill_rows"]) for i in range(3)]==[1025,513,513],batches[12:15]
    expected_pipe=int(args[args.index("--gpus")+1]=="0,1")
    assert bool(int(batches[14][2]["mtp_prefill_pipeline"]))==bool(expected_pipe),batches[14]
    print("MTP prefill: exact proposals and outputs across window boundaries, reuse, and image embeddings")

    # A prefix cancelled before the retained window must not be used by a later MTP request.
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as proc:
        def send(s):proc.stdin.write(s+"\n");proc.stdin.flush()
        try:
            assert any(line.startswith("READY ") for line in proc.stdout)
            send("GEN 12 "+csv(ids(4096)))
            assert any(line.startswith("PP ") for line in proc.stdout)
            send("STOP")
            for line in proc.stdout:
                if line.startswith("PP "):assert int(line.split()[1])<=640,line
                if line.startswith("DONE "):
                    assert line.split()[5]=="cancel",line
                    break
            send("GEN 12 "+csv(ids(640)))
            actual=next(line.split() for line in proc.stdout if line.startswith("DONE "))
            assert int(actual[8])==0 and actual[5]=="limit",actual
        finally:
            send("QUIT");proc.wait(timeout=10)
    print("MTP prefill: cancelled prompt was not reused")


def check_mtp_decode_cache(args):
    q8=args[args.index("--kv")+1]=="q8"
    args=[*args,"--chunk","128"]
    commands=[]
    # The sliding cache has 512 + 128 + 3 slots. Exercise decode at and
    # around its boundary, with prefill unchanged through both variants.
    for length in (511,642,643,644):
        ids=",".join(str(1+i%60) for i in range(length))
        for graphs in (0,1):
            commands.extend([f"GEN 12 graphs={graphs} trace_draft=1 {ids}","WRAP"])
    p=subprocess.run(args,input="\n".join([*commands,"QUIT"])+"\n",text=True,capture_output=True,check=True)
    batches=mtp_batches(p.stdout)
    assert len(batches)==8,p.stdout
    for fast,full in zip(batches[::2],batches[1::2]):
        assert fast[:2]==full[:2] and len(fast[0])==12 and fast[1],(fast,full)
        assert fast[3][6:8]==full[3][6:8],(fast,full)
        assert int(fast[2]["mtp_prefill_rows"])==int(full[2]["mtp_prefill_rows"]),(fast,full)
        assert int(fast[2]["mtp_decode_kv_head_rows"])==(3*len(fast[0]) if q8 else 0),fast
        assert int(full[2]["mtp_decode_kv_head_rows"])==0,full
    print(args[args.index("--kv")+1],"MTP decode cache: outputs and proposals match across graph and cache paths")


def check_dense_ffn_clamp(exe: Path, folder: Path):
    model=folder/"clamped-dense.gguf"
    clamps=(.08,.14,0.0,.22)
    w=fixture(model,dense_clamps=clamps)
    tokens=list(range(1,21))
    expected=target(w,tokens,4,dense_clamps=clamps)
    assert np.max(np.abs(expected-target(w,tokens,4)))>.01  # the fixture actually clips
    dump=folder/"clamped-dense.logits"
    for mode in ("dense","csa"):
        args=[str(exe),"--model",str(model),"--drafting","off","--attention-mode",mode,
              "--gpus","0","--kv","f16","--max-context","8192","--chunk","8",
              "--ids",",".join(map(str,tokens)),"--gen","0","--dump-logits",str(dump)]
        subprocess.run(args,capture_output=True,check=True)
        out=np.fromfile(dump,dtype="<f4")
        np.testing.assert_allclose(out,expected,rtol=0,atol=6e-4)
        print(mode,"dense FFN clamp max error",float(np.max(np.abs(out-expected))))


def check_sampling_seeds(exe, model, tokens, second_gpu):
    args=[str(exe),"--model",str(model),"--drafting","off","--no-learn",
          "--gpus","0,1" if second_gpu else "0","--chunk","33","--max-context","8192"]
    ids=','.join(map(str,tokens))
    options=["temperature=1 seed=42"]*2 + ["temperature=1 seed=0"]*2 + ["temperature=1"]*6 + ["temperature=0"]*2
    commands=[line for opt in options for line in ("WRAP",f"GEN 16 {opt} {ids}")]
    p=subprocess.run(args,input='\n'.join([*commands,"QUIT"])+"\n",text=True,capture_output=True,check=True)
    results=[tuple(batch[0]) for batch in mtp_batches(p.stdout)]
    assert len(results)==len(options) and all(len(row)==16 for row in results),p.stdout
    assert results[0]==results[1] and results[2]==results[3],results
    assert results[0]!=results[2] and len(set(results[4:10]))>1,results
    assert results[10]==results[11],results
    print("Sampling uses fresh randomness without a seed, preserves explicit seeds, and keeps greedy deterministic")


def check_mixed_and_serial(exe, model, folder, w, tokens, second_gpu):
    dump=folder/"precision.logits"
    args=[str(exe),"--model",str(model),"--chunk","33","--max-context","8192",
          "--gpus","0,1" if second_gpu else "0","--kv","q8","--kv-swa","f16","--kv-csa","q8"]
    prompt=','.join(map(str,tokens))
    for bf16 in (False,True):
        mode=["--bf16-boundaries"] if bf16 else []
        results=[]
        for attention in ("dense","csa"):
            subprocess.run([*args,*mode,"--drafting","off","--attention-mode",attention,
                            "--ids",prompt,"--gen","0","--dump-logits",str(dump)],capture_output=True,check=True)
            result=np.fromfile(dump,dtype="<f4")
            expected=target(w,tokens,4,q8=False,q8_csa=True,bf16_boundaries=bf16)
            # BLAS reduction order can tip a value across a BF16 rounding tie.
            error=np.abs(result-expected)
            assert error.mean()<(4e-4 if bf16 else 1e-4),error.mean()
            np.testing.assert_allclose(result,expected,rtol=0,atol=1.3e-3 if bf16 else 4e-4)
            results.append(result)
        np.testing.assert_array_equal(*results) # The short prefix never selects sparse regions.
    print("Mixed F16 SWA / Q8 global KV and BF16 boundaries match independent NumPy")
    # Compare complete target sequences, with rejected and accepted guesses
    # across region boundaries, and use the exact same seed and placement.
    available=','.join(str(1+i%60) for i in range(4103))
    lines=[]
    for prompt in (prompt,available):
        for tune in ("spec=1", "mtp_verify=serial", "mtp_verify=batch"):
            lines.extend(["WRAP",f"GEN 21 {tune} temperature=1.0 top_p=0.95 seed=42 {prompt}"])
    p=subprocess.run([*args,"--drafting","mtp","--bf16-boundaries","--dump-logits",str(dump)],
                     input='\n'.join([*lines,"QUIT"])+"\n",text=True,capture_output=True,check=True)
    batches=mtp_batches(p.stdout)
    assert len(batches)==6 and np.fromfile(dump,dtype="<f4").size==6*len(w["output.weight"])
    for a,b,c in zip(batches[::3],batches[1::3],batches[2::3]):
        assert a[0]==b[0]==c[0],(a,b,c)
        assert int(b[3][7])>0 and int(c[3][7])>0,(b,c)
    assert any(int(x[3][6])<int(x[3][7]) for x in batches),batches
    print("Serial MTP and batched MTP match target-only output across CSA boundary; rejected drafts covered")


def check(exe: Path, second_gpu=False):
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        check_dense_ffn_clamp(exe,folder)
        model=folder/"synthetic.gguf"
        sidecar=folder/"external draft.gguf"
        w=fixture(model,sidecar=sidecar)
        tokens=list(range(1,21))
        check_sampling_seeds(exe,model,tokens,second_gpu)
        check_mixed_and_serial(exe,model,folder,w,tokens,second_gpu)
        for kv in ("f16","q8"):
            args=[str(exe),"--model",str(model),"--chunk","8","--max-context","8192",
                  "--gpus","0,1" if second_gpu else "0","--kv",kv]
            dump=folder/"logits.bin"
            p=subprocess.run([*args,"--ids",",".join(map(str,tokens)),"--gen","0","--dump-logits",str(dump)],
                             text=True,capture_output=True,check=True)
            out=np.fromfile(dump,dtype="<f4")
            expected=target(w,tokens,4,kv=="q8")
            np.testing.assert_allclose(out,expected,rtol=0,atol=6e-4)
            assert out.argmax()==expected.argmax()
            print(kv,"exact-forward max error",float(np.max(np.abs(out-expected))))
            dense=["--attention-mode","dense"]
            subprocess.run([*args,*dense,"--ids",",".join(map(str,tokens)),"--gen","0","--dump-logits",str(dump)],
                           text=True,capture_output=True,check=True)
            np.testing.assert_array_equal(np.fromfile(dump,dtype="<f4"),out)
            # Cross the 512-region threshold in both modes. Keep the fixture's MTP heads active.
            prompt=",".join(str(1+i%121) for i in range(4210))
            for mode in ("csa","dense"):
                p=subprocess.run([*args,"--attention-mode",mode],input=f"GEN 2 {prompt}\nQUIT\n",
                                 text=True,capture_output=True,check=True)
                assert "ERR " not in p.stdout and f"attention_mode={mode} " in p.stdout,p.stdout[-2000:]
                stat=next(line for line in p.stdout.splitlines() if line.startswith("STAT "))
                counts=dict(item.split("=",1) for item in stat.split()[1:])
                assert bool(int(counts["csa_select_calls"]))==(mode=="csa"),stat
                assert bool(int(counts["dense_attention_calls"]))==(mode=="dense"),stat
            print(kv,"dense and CSA short logits match exactly; long requests use different attention paths")
            # Several requests in the same process, forcing prefix reuse, divergence and MTP verification.
            prompts=[tokens,tokens+[7,8],tokens[:12]+[6],tokens]
            inp="".join(f"GEN 9 {keys}{','.join(map(str,t))}\n" for keys in
                        ("","temperature=0.7 top_k=8 seed=37 ") for t in prompts)+"QUIT\n"
            expected_text=None
            for extra in (["--drafting","off","--expert-misses","cpu"],[],["--drafter",str(sidecar)]):
                p=subprocess.run([*args,*extra],input=inp,text=True,capture_output=True,check=True)
                done=[l for l in p.stdout.splitlines() if l.startswith("DONE ")]
                assert len(done)==8 and "ERR " not in p.stdout,p.stdout
                info=next(x for x in p.stdout.splitlines() if x.startswith("INFO engine_kind="))
                if "--drafting" in extra:
                    assert "drafting=off " in info and "expert_misses=cpu" in info,info
                else:
                    for opt in ("drafting=mtp ","adaptive_mtp=0 ","expert_misses=auto ","draft_max=3"):
                        assert opt in info,info
                    assert any(int(x.split()[7])>0 for x in done),p.stdout
                texts=[l for l in p.stdout.splitlines() if l.startswith("T ")]
                if expected_text is None: expected_text=texts
                else: assert texts==expected_text, (texts,expected_text)
            print(kv,"target-only, embedded and external MTP greedy and sampled sequences match in eight requests")
            check_mtp_prefill(args,folder)
            check_mtp_decode_cache(args)


        eos_file=folder/"with-eos.gguf"
        eos=int(target(w,tokens,4).argmax())
        fixture(eos_file,eos=eos)
        args=[str(exe),"--model",str(eos_file),"--chunk","8","--max-context","8192"]
        prompt=','.join(map(str,tokens))
        p=subprocess.run([*args,"--ids",prompt,"--gen","3"],text=True,capture_output=True,check=True)
        assert f"T {eos}" in p.stdout.splitlines(),p.stdout
        assert any(row.startswith("DONE ") and row.split()[5]=="eos" for row in p.stdout.splitlines()),p.stdout
        with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    if line.startswith("READY "):break
                else:raise RuntimeError("no READY")
                proc.stdin.write("GEN 4096 "+','.join(["1"]*1024)+"\n");proc.stdin.flush()
                if not proc.stdout.readline().startswith("PP "):raise RuntimeError("no PP")
                proc.stdin.write("STOP\n");proc.stdin.flush()
                stop=next(row for row in proc.stdout if row.startswith("DONE "))
                assert stop.split()[5]=="cancel",stop
                proc.stdin.write(f"GEN 3 {prompt}\n");proc.stdin.flush()
                assert next(row for row in proc.stdout if row.startswith("DONE ")).split()[5]=="eos"
            finally:
                proc.stdin.write("QUIT\n");proc.stdin.flush()
                proc.wait(timeout=10)
        print("EOS token and cancel followed by a new request passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=Path)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--two-gpus",action="store_true")
    a=p.parse_args()
    if a.fixture:fixture(a.fixture)
    if a.exe:check(a.exe,a.two_gpus)

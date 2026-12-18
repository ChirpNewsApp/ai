import os, tempfile, threading
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
import torch
import gradio as gr
from shap_e.diffusion.sample import sample_latents
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.models.download import load_model, load_config
from shap_e.util.notebooks import decode_latent_mesh
import trimesh
lock=threading.Lock()
models={}
def generate(prompt, steps, guidance, progress=gr.Progress()):
    if not prompt.strip(): raise gr.Error('Enter a description first.')
    with lock:
        progress(0.05, desc='Loading AI weights (first run downloads models)')
        if not models:
            device=torch.device('cpu')
            models.update(xm=load_model('transmitter',device=device), model=load_model('text300M',device=device), diffusion=diffusion_from_config(load_config('diffusion')))
        progress(0.2,desc='Generating geometry')
        with torch.no_grad():
            latent=sample_latents(batch_size=1,model=models['model'],diffusion=models['diffusion'],guidance_scale=float(guidance),model_kwargs=dict(texts=[prompt]),progress=True,clip_denoised=True,use_fp16=False,use_karras=True,karras_steps=int(steps),sigma_min=1e-3,sigma_max=160,s_churn=0)[0]
            mesh=decode_latent_mesh(models['xm'],latent).tri_mesh()
        folder=tempfile.mkdtemp(prefix='modelforge-')
        ply=os.path.join(folder,'model.ply')
        with open(ply,'wb') as f: mesh.write_ply(f)
        asset=trimesh.load(ply,process=False)
        glb=os.path.join(folder,'model.glb'); obj=os.path.join(folder,'model.obj')
        asset.export(glb); asset.export(obj)
        return glb,[glb,obj,ply]
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import secrets, zipfile, io, shutil, time
import uvicorn
api=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
api.add_middleware(CORSMiddleware,allow_origins=['https://modelforge-ai-jaxonconnerlepa-3180.vercel.app'],allow_methods=['GET','POST'],allow_headers=['Content-Type'])
class Job(BaseModel):
    prompt: str=Field(min_length=1,max_length=500)
    steps: int=Field(default=32,ge=16,le=64)
    guidance: float=Field(default=15,ge=5,le=20)
jobs={}
guard=threading.Lock()
last={}
def worker(key,job):
    try:
        glb,files=generate(job.prompt,job.steps,job.guidance,progress=lambda *a,**k:None)
        try:
            out=io.BytesIO()
            with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
                for f in files: z.write(f,os.path.basename(f))
            result={'status':'ready','data':out.getvalue(),'at':time.monotonic()}
        finally: shutil.rmtree(os.path.dirname(glb),ignore_errors=True)
    except Exception:
        import traceback
        traceback.print_exc()
        result={'status':'error','at':time.monotonic()}
    with guard: jobs[key]=result
@api.get('/health')
def health(): return {'online':True}
@api.post('/generate',status_code=202)
def run(job:Job,request:Request):
    if not job.prompt.strip(): raise HTTPException(400,'Enter a prompt')
    ip=request.headers.get('cf-connecting-ip','local')
    now=time.monotonic()
    with guard:
        for k in list(jobs):
            if jobs[k]['status']!='running' and now-jobs[k]['at']>900: del jobs[k]
        for k in list(last):
            if now-last[k]>60: del last[k]
        if any(j['status']=='running' for j in jobs.values()): raise HTTPException(429,'Engine busy. Try again later.')
        if len(jobs)>=10 or now-last.get(ip,-100)<60: raise HTTPException(429,'Please try again later.')
        key=secrets.token_urlsafe(24)
        last[ip]=now
        jobs[key]={'status':'running','at':now}
        threading.Thread(target=worker,args=(key,job),daemon=True).start()
    return {'id':key}
@api.get('/jobs/{key}')
def status(key:str):
    with guard:
        j=jobs.get(key)
        if not j: raise HTTPException(404,'Job expired')
        return {'status':j['status']}
@api.get('/jobs/{key}/download')
def download(key:str):
    with guard:
        j=jobs.get(key)
        if not j or j['status']!='ready': raise HTTPException(404,'Not ready')
        return Response(j['data'],media_type='application/zip')
if __name__=='__main__':
    print('Public engine starting on port 7860. Keep this window open.',flush=True)
    uvicorn.run(api,host='127.0.0.1',port=7860)

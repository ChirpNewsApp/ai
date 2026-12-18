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
from fastapi import FastAPI, HTTPException, Header, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import secrets, zipfile, io, shutil
import uvicorn
TOKEN=secrets.token_urlsafe(24)
api=FastAPI()
api.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['GET','POST','OPTIONS'],allow_headers=['*'])
@api.middleware('http')
async def private_network(request, call_next):
    response=await call_next(request)
    response.headers['Access-Control-Allow-Private-Network']='true'
    return response
class Job(BaseModel):
    prompt: str=Field(min_length=1,max_length=500)
    steps: int=Field(default=32,ge=16,le=64)
    guidance: float=Field(default=15,ge=5,le=20)
@api.post('/generate')
def run(job:Job, x_engine_token:str=Header(default='')):
    if not secrets.compare_digest(x_engine_token,TOKEN): raise HTTPException(401,'Invalid engine token')
    glb, files=generate(job.prompt,job.steps,job.guidance,progress=lambda *a,**k:None)
    try:
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            for f in files: z.write(f,os.path.basename(f))
        return Response(out.getvalue(),media_type='application/zip')
    finally: shutil.rmtree(os.path.dirname(glb),ignore_errors=True)
if __name__=='__main__':
    print('\nENGINE TOKEN: '+TOKEN+'\nKeep this window open.\n',flush=True)
    uvicorn.run(api,host='127.0.0.1',port=7860)

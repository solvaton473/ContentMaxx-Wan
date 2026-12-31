function notebook(job,source,dependencies){
 const payload=btoa(Array.from(new TextEncoder().encode(JSON.stringify(job)),c=>String.fromCharCode(c)).join(''))
 const cell=(id,source,markdown=false)=>({id,cell_type:markdown?'markdown':'code',metadata:{},source:source.split(/(?<=\n)/),...markdown?{}:{outputs:[],execution_count:null}})
 const packages=dependencies.trim().split(/\r?\n/)
 if(!packages.every(x=>/^[a-zA-Z0-9.,<>=_-]+$/.test(x)))throw Error('Unexpected dependency list')
 const install=packages.map(x=>'"'+x+'"').join(' ')
 return {nbformat:4,nbformat_minor:5,metadata:{accelerator:'GPU',kernelspec:{name:'python3',display_name:'Python 3',language:'python'}},cells:[
 cell('intro','# Solvaton Vision 1.0 · Wan 2.1\nChoose a free NVIDIA GPU runtime, then run all cells. A CUDA build of PyTorch must be installed. Model weights download from Hugging Face. Free GPU availability varies. The prompt is embedded as data below. Keep this notebook private if it contains sensitive material.',true),
 cell('requirements','import torch\nif not torch.cuda.is_available():\n    raise RuntimeError("Choose Runtime > Change runtime type > GPU. If no free GPU is available, try later.")\nprint(torch.cuda.get_device_name(0))\n%pip install -q '+install),
 cell('pipeline',source.split('# Desktop entry')[0]),
 cell('settings','import base64\njob = json.loads(base64.b64decode("'+payload+'"))\nprint(job)'),
 ...(job.adapter?[cell('adapter',`from google.colab import files
from safetensors.torch import load
uploaded = files.upload()
if len(uploaded)!=1: raise ValueError("Select one Vision 1.0 .safetensors file")
name, raw = next(iter(uploaded.items()))
if not name.endswith('.safetensors') or len(raw)>1000000: raise ValueError("Expected a Vision 1.0 adapter")
adapter = load(raw)`)]:[]),
 cell('render','generate(job, "Solvaton-Vision.mp4"'+(job.adapter?', adapter=adapter':'')+')'),
 cell('download','from IPython.display import Video, display\ndisplay(Video("Solvaton-Vision.mp4", embed=True, width=480))\ntry:\n    from google.colab import files\n    files.download("Solvaton-Vision.mp4")\nexcept ImportError:\n    print("Saved Solvaton-Vision.mp4 in the notebook folder.")')
 ]}
}
if(typeof document!=='undefined'){
 const q=id=>document.getElementById(id),embedded=parent!==window
 const desktop=embedded&&location.hostname==='127.0.0.1'&&location.search==='?desktop'
 if(embedded)document.body.classList.add('embed')
 const status=m=>q('status').textContent=m
 const job=()=>({adapter:q('model').value==='custom',prompt:[q('prompt').value.trim(),q('look').value].filter(Boolean).join('. ').slice(0,1200),negative:q('negative').value.trim(),ratio:q('ratio').value,steps:+q('steps').value,frames:+q('frames').value,seed:+q('seed').value})
 q('model').onchange=()=>{
 const custom=q('model').value==='custom'
 q('local').hidden=!desktop||custom
 q('hint').hidden=!custom
 }
 const example='Photorealistic tracking shot at sunrise on the coast of Grenada. A small wooden fishing boat drifts past the camera, warm light catches the ripples, palm trees move gently in the distance, natural colors, steady motion.'
 q('example').onclick=()=>{q('prompt').value=example;q('seed').value=473;q('prompt').focus()}
 const refresh=()=>q('spec').textContent=({'16:9':'832 × 480','9:16':'480 × 832','1:1':'624 × 624','4:5':'560 × 704'})[job().ratio]+' · 16 fps'
 q('ratio').onchange=refresh;refresh()
 const read=async name=>{const r=await fetch(name);if(!r.ok)throw Error('Unable to load '+name);return r.text()}
 q('settings').onsubmit=async e=>{
 e.preventDefault()
 try{
 const spec=job()
 if(!q('prompt').value.trim())throw Error('Enter your shot description.')
 const [src,req]=await Promise.all([read('generate.py'),read('requirements.txt')])
 if(!src.includes('# Desktop entry'))throw Error('Unable to load the model runner.')
 const file=new Blob([JSON.stringify(notebook(spec,src,req),null,2)],{type:'application/x-ipynb+json'})
 const a=document.createElement('a');a.href=URL.createObjectURL(file);a.download='Solvaton-Vision.ipynb';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000)
 status('Notebook ready. Upload it to a GPU runtime to render the shot.')
 }catch(err){status(err.message)}
 }
 let result
 function preview(blob){
 if(!blob||!blob.size||blob.size>90000000)return status('Choose an MP4 under 90 MB.')
 if(result)URL.revokeObjectURL(q('preview').src)
 result=blob
 q('preview').hidden=false;q('preview').src=q('save').href=URL.createObjectURL(blob)
 q('save').hidden=false;q('use').hidden=!embedded
 q('preview').onerror=()=>{q('use').hidden=true;status('Cannot decode this video. Choose an H.264 MP4.')}
 status(embedded?'Preview your clip, then add it to the storyboard.':'Preview your clip here. Use Import media in ContentMaxx to edit it.')
 }
 q('clip').onchange=e=>preview(e.target.files[0])
 q('use').onclick=()=>{if(result&&embedded){q('use').disabled=true;parent.postMessage({type:'wan-result',blob:result,ratio:job().ratio},location.origin)}}
 window.addEventListener('message',e=>{
 if(!embedded||e.source!==parent||e.origin!==location.origin)return
 if(e.data?.type==='wan-error'){q('use').disabled=false;status(e.data.message)}
 if(e.data?.type==='wan-init'){q('ratio').value=e.data.ratio;q('prompt').value=e.data.prompt.slice(0,1200);refresh()}
 })
 if(embedded)parent.postMessage({type:'wan-ready'},location.origin)
 if(desktop){
 q('local').hidden=false
 q('local').onclick=async()=>{
 if(!q('settings').reportValidity()||!job().prompt)return
 if(!confirm('Run Wan on this computer? The first run downloads several GB from Hugging Face.'))return
 q('local').disabled=true
 try{
 const response=await fetch('/wan-local',{method:'POST',headers:{'x-studio':'1','Content-Type':'application/json'},body:JSON.stringify(job())})
 const info=await response.json()
 if(!response.ok)throw Error(info.error)
 for(;;){
 const r=await fetch('/wan-local/'+info.id,{cache:'no-store'})
 if(r.headers.get('content-type')==='video/mp4'){preview(await r.blob());break}
 const state=await r.json()
 if(state.error)throw Error(state.error)
 status(state.stage);await new Promise(done=>setTimeout(done,3000))
 }
 }catch(err){status(err.message)}finally{q('local').disabled=false}
 }
 }
}

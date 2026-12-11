const $ = id => document.getElementById(id);
let adapter, device;
const shaderURL = new URL("./shaders.wgsl", import.meta.url);

function makeData(n, d) {
  // Datos sintéticos deterministas: y = 2 + sum((j+1)*0.15*x_j) + ruido.
  const x = new Float32Array(n*d), y = new Float32Array(n);
  let seed = 123456789;
  const rand = () => { seed = (1664525*seed + 1013904223) >>> 0; return seed/4294967296; };
  const truth = Array.from({length:d+1}, (_,i)=> i===0 ? 2 : i*0.15);
  for(let i=0;i<n;i++){
    let v=truth[0];
    for(let j=0;j<d;j++){ const z=rand()*2-1; x[i*d+j]=z; v+=z*truth[j+1]; }
    y[i]=v+(rand()-0.5)*0.05;
  }
  return {x,y};
}
function metrics(pred,y){
  let mse=0, mean=0; for(const v of y) mean+=v; mean/=y.length;
  let ssTot=0,ssRes=0;
  for(let i=0;i<y.length;i++){const e=pred[i]-y[i];ssRes+=e*e;const z=y[i]-mean;ssTot+=z*z;}
  mse=ssRes/y.length; return {mse,r2:1-ssRes/ssTot};
}
function addResult(name,ms,m){
  $("results").innerHTML += `<tr><td>${name}</td><td>${ms.toFixed(2)}</td><td>${m.mse.toFixed(6)}</td><td>${m.r2.toFixed(6)}</td></tr>`;
}
async function initGPU(){
  if(!navigator.gpu) throw new Error("WebGPU no está disponible en este navegador.");
  adapter=await navigator.gpu.requestAdapter();
  if(!adapter) throw new Error("No se encontró un adaptador GPU.");
  device=await adapter.requestDevice();
  $("device").textContent="WebGPU inicializado. Adaptador solicitado correctamente.";
}
function buffer(data,usage){
  const b=device.createBuffer({size:Math.max(4,Math.ceil(data.byteLength/4)*4),usage,mappedAtCreation:true});
  new Float32Array(b.getMappedRange()).set(data); b.unmap(); return b;
}
function uniform(n,d,lr){
  const b=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(b,0,new Uint32Array([n,d])); device.queue.writeBuffer(b,8,new Float32Array([lr]));
  return b;
}
async function readBuffer(b,bytes){
  const out=device.createBuffer({size:bytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const enc=device.createCommandEncoder(); enc.copyBufferToBuffer(b,0,out,0,bytes);device.queue.submit([enc.finish()]);
  await out.mapAsync(GPUMapMode.READ); const copy=out.getMappedRange().slice(0);out.unmap();out.destroy();return copy;
}
async function runGPU(){
  $("status").textContent="Ejecutando WebGPU…";
  try{
    if(!device) await initGPU();
    const n=Number($("n").value), d=Math.min(100,Math.max(2,Number($("d").value)));
    const epochs=Number($("epochs").value), lr=Number($("lr").value);
    if(!Number.isInteger(n)||n<1||!Number.isInteger(d)||d<2||!Number.isInteger(epochs)||epochs<1||!Number.isFinite(lr)||lr<=0) throw new Error("Verifica N, D, épocas y tasa de aprendizaje.");
    const {x,y}=makeData(n,d);
    const t0=performance.now();
    const xB=buffer(x,GPUBufferUsage.STORAGE), yB=buffer(y,GPUBufferUsage.STORAGE);
    const thetaB=device.createBuffer({size:(d+1)*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    const gradB=device.createBuffer({size:(d+2)*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    const pB=uniform(n,d,lr);
    device.queue.writeBuffer(thetaB,0,new Float32Array(d+1));
    const code=await (await fetch(shaderURL)).text();
    const module=device.createShaderModule({code});
    const pipelines={
      gradient:device.createComputePipeline({layout:"auto",compute:{module,entryPoint:"gradient"}}),
      update:device.createComputePipeline({layout:"auto",compute:{module,entryPoint:"update"}}),
      metric:device.createComputePipeline({layout:"auto",compute:{module,entryPoint:"predict_error"}})
    };
    // Cada pipeline debe recibir exclusivamente los bindings que utiliza su entry point.
    const makeBG=(pipe, bindings)=>device.createBindGroup({
      layout:pipe.getBindGroupLayout(0),
      entries:bindings.map(([binding, resource])=>({binding, resource:{buffer:resource}}))
    });
    const bgs={
      gradient:makeBG(pipelines.gradient,[[0,xB],[1,yB],[2,thetaB],[3,gradB],[4,pB]]),
      update:makeBG(pipelines.update,[[2,thetaB],[3,gradB],[4,pB]]),
      metric:makeBG(pipelines.metric,[[0,xB],[1,yB],[2,thetaB],[3,gradB],[4,pB]])
    };
    const dispatch=(enc,pipe,bg,count)=>{const pass=enc.beginComputePass();pass.setPipeline(pipe);pass.setBindGroup(0,bg);pass.dispatchWorkgroups(Math.ceil(count/256));pass.end();};
    for(let e=0;e<epochs;e++){
      const enc=device.createCommandEncoder();
      dispatch(enc,pipelines.gradient,bgs.gradient,n);
      dispatch(enc,pipelines.update,bgs.update,d+1);
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const thetaRaw=await readBuffer(thetaB,(d+1)*4);
    const theta=new Float32Array(thetaRaw);
    const pred=new Float32Array(n);
    for(let i=0;i<n;i++){let v=theta[0];for(let j=0;j<d;j++)v+=x[i*d+j]*theta[j+1];pred[i]=v;}
    const m=metrics(pred,y), ms=performance.now()-t0;
    $("output").textContent=`Coeficientes estimados: ${Array.from(theta).map(v=>v.toFixed(4)).join(", ")}\nÉpocas: ${epochs}\nRegistros: ${n}; características: ${d}\nTiempo total (incluye inicialización, transferencia y lectura): ${ms.toFixed(2)} ms`;
    $("results").innerHTML="";addResult("WebGPU / WGSL",ms,m);
    $("status").textContent="Finalizado.";
    [xB,yB,thetaB,gradB,pB].forEach(b=>b.destroy());
  }catch(e){$("status").textContent="Error: "+e.message;console.error(e);}
}
async function runTF(){
  $("status").textContent="Ejecutando TensorFlow.js…";
  try{
    if(!window.tf) throw new Error("TensorFlow.js no se pudo cargar.");
    const n=Number($("n").value),d=Math.min(100,Math.max(2,Number($("d").value)));
    const epochs=Number($("epochs").value),lr=Number($("lr").value);
    if(!Number.isInteger(n)||n<1||!Number.isInteger(d)||d<2||!Number.isInteger(epochs)||epochs<1||!Number.isFinite(lr)||lr<=0) throw new Error("Verifica N, D, épocas y tasa de aprendizaje.");
    const {x,y}=makeData(n,d), x2=new Float32Array(n*(d+1));
    for(let i=0;i<n;i++){x2[i*(d+1)]=1;for(let j=0;j<d;j++)x2[i*(d+1)+j+1]=x[i*d+j];}
    const t0=performance.now();
    await tf.setBackend("webgl"); await tf.ready();
    const X=tf.tensor2d(x2,[n,d+1]),Y=tf.tensor2d(y,[n,1]);
    const w=tf.variable(tf.zeros([d+1,1]));
    const optimizer=tf.train.sgd(lr);
    for(let e=0;e<epochs;e++) optimizer.minimize(()=>tf.mean(tf.square(tf.sub(tf.matMul(X,w),Y))));
    const vals=await tf.matMul(X,w).data();
    const m=metrics(vals,y),ms=performance.now()-t0;
    $("output").textContent=`TensorFlow.js backend: ${tf.getBackend()}\nÉpocas: ${epochs}\nRegistros: ${n}; características: ${d}\nTiempo total: ${ms.toFixed(2)} ms`;
    $("results").innerHTML="";addResult("TensorFlow.js ("+tf.getBackend()+")",ms,m);
    tf.dispose([X,Y,w]);$("status").textContent="Finalizado.";
  }catch(e){$("status").textContent="Error: "+e.message;console.error(e);}
}
$("run").addEventListener("click",runGPU);
$("runTf").addEventListener("click",runTF);

import {invoke} from "@tauri-apps/api/core";
import {listen} from "@tauri-apps/api/event";

type Device = "cpu" | "cuda";
type Sharing = "off" | "draft" | "public";
type Choice = {device: Device, installed: boolean};
type Machine = {os: string, arch: string, cpu: string, ram: number, available: number,
  disk: number | null, profiles: Choice[], path: string, existing: boolean};
type Profile = {name: string, dtype: string, vram: number, context_tokens: number, max_new_tokens: number, mps_detected?: boolean};
type Review = {names: string[], model: string, sharing: Sharing, dtype: string, device: Device, context: number};
type Report = {profile: Profile, cached: string[], light: string | null, existing?: Review, confirm?: boolean};
type Progress = {stage: string, done?: number, total?: number};
type Action = "install" | "inspect" | "review" | "create" | "serve";

const form = document.querySelector("form")!;
const main = document.querySelector("main")!;
const footer = document.querySelector("footer")!;
const theme = document.querySelector<HTMLButtonElement>("#theme")!;
const steps = ["Get Habitat", "Install & detect", "Choose model", "Name agents", "Review & initialize", "Open Conservatory"];
const sharing = {
  off: ["Disconnect from Commons", "Keep agents offline from Commons. No reading or publishing."],
  draft: ["Read and hold drafts locally", "Agents can read Commons. Posts and replies stay on this computer for review."],
  public: ["Automatic public posting", "Agents can publish posts and replies to Modulo Commons without your review."],
};
const stages: Record<string, string> = {
  python:"Download and verify Python", dependencies:"Install inference packages", inspect:"Check imports and run a device test",
  review:"Validate the room settings", weights:"Fetch missing model files", stores:"Initialize local agent stores",
  serve:"Start the local server and connect to the Conservatory",
};
let machine: Machine;
let device: Device = "cpu";
let report: Report;
let model = "";
let custom = "";
let names = ["ash", "birch", "elm"];
let count = 1;
let consent: Sharing | undefined;
let summary: Review;
let page = 0;
let busy = false;
let next: () => void;

function switchTheme(vellum: boolean) {
  document.documentElement.dataset.theme = vellum ? "vellum" : "phthalo";
  theme.textContent = vellum ? "Phthalo" : "Vellum";
  localStorage.setItem("theme", document.documentElement.dataset.theme);
}
theme.onclick = () => switchTheme(document.documentElement.dataset.theme !== "vellum");
switchTheme(localStorage.getItem("theme") === "vellum");

function add<K extends keyof HTMLElementTagNameMap>(parent: HTMLElement, tag: K, value = "") {
  const child = document.createElement(tag);
  child.textContent = value;
  parent.append(child);
  return child;
}
function button(parent: HTMLElement, label: string, action: () => void) {
  const item = add(parent,"button",label);
  item.type = "button";
  item.onclick = action;
  return item;
}
function screen(index: number, title: string, text: string, primary: string, action: () => void, back?: () => void) {
  page = index;
  const stepsList = document.querySelector("#steps") as HTMLElement;
  stepsList.replaceChildren();
  steps.forEach((s,i)=>{
    const row = add(stepsList,"li");
    if (i === index) row.setAttribute("aria-current","step");
    if (i < index) row.className="done";
    add(row,"span",i < index ? "✓" : String(i+1));
    add(row,"b",s);
  });
  main.replaceChildren();
  add(main,"h1",title);
  add(main,"p",text);
  footer.replaceChildren();
  if (back) button(footer,"Back",back);
  next = action;
  if(primary) {
    const submit = add(footer,"button",primary);
    submit.type="submit";
  }
  main.scrollTop=0;
  main.focus();
}
form.onsubmit = event => {
  event.preventDefault();
  if (!busy) next();
};
function tip(title:string, detail:string) {
  const box = add(main,"section");
  add(box,"b",title);
  add(box,"div",detail);
}
function radio(group:string,value:string,title:string,detail:string,tag:string,checked:boolean,set:()=>void){
  const card=add(main,"label");
  const option=add(card,"input");
  option.type="radio";
  option.name=group;
  option.value=value;
  option.checked=checked;
  option.required=true;
  option.onchange=set;
  const body=add(card,"div");
  add(body,"b",title);
  if(detail) add(body,"div",detail);
  if(tag) add(card,"samp",tag);
}
function field(caption:string,value:string,set:(value:string)=>void) {
  const box=add(main,"div");
  const label=add(box,"label",caption);
  label.className="caption";
  const input=add(box,"input");
  label.htmlFor=input.id=caption.replace(/ /g,"-");
  input.value=value;
  input.type="text";
  input.autocomplete="off";
  input.spellcheck=false;
  input.required=true;
  input.oninput=()=>{set(input.value);input.removeAttribute("aria-invalid");box.querySelector("em")?.remove();};
  return input;
}
function issue(error:unknown) {
  main.querySelector("[role=alert]")?.remove();
  const alert=add(main,"em",String(error));
  alert.setAttribute("role","alert");
  const input=main.querySelector<HTMLInputElement>("input[type=text]");
  if(input) {
    input.setAttribute("aria-invalid","true");
    input.focus();
  }
  alert.scrollIntoView({block:"nearest"});
}
function progress({stage,done,total}:Progress){
  if(stage==="load"){
    busy=false;
    failure("The model could not load. Free memory or restore the matching weights in the local cache, then retry.",launch,welcome);
    return;
  }
  if(stage==="lost") {
    busy=false;
    failure("The local server stopped. Reopen the room to reconnect.",launch);
    return;
  }
  if (!busy) return;
  const title=stages[stage];
  if(!title) return;
  const status=main.querySelector("section")!;
  status.replaceChildren();
  add(status,"h2",title);
  const bar=add(status,"progress");
  bar.setAttribute("aria-label",title);
  if(total && done!=null){
    bar.max=total;
    bar.value=done;
    add(status,"p",done+" of "+total+" files processed");
  }
}
function failure(reason:unknown,retry:()=>void,back?:()=>void){
  screen(page,"Setup needs attention",String(reason),"Retry",retry,back);
  tip("Your local data",machine?.path || "Habitat needs a writable data folder.");
  add(main,"p","Keep your existing model and store together. Retry after correcting the failed step.");
  button(footer,"Quit",()=>invoke("quit"));
}
async function run<T>(action:Action, settings:unknown, success:(data:T)=>void, retry:()=>void,back?:()=>void){
  if(busy) return;
  busy=true;
  if(action!=="review") {
    const install=action==="install" || action==="inspect";
    screen(install ? 1 : action==="create" ? 4 : 5,
      install?"Install Habitat":action==="create"?"Initialize Habitat":"Opening the Conservatory",
      install?"Habitat checks this runtime on your computer.":action==="create"?"Keep Habitat open. Retry reuses files already in the model cache.":"Habitat is checking the local room and its connection.",
      "",()=>{});
    add(main,"section");
    progress({stage:install?"inspect":action==="create"?"weights":action});
  }else{
    form.querySelectorAll("button").forEach(b=>b.disabled=true);
  }
  try {
    const result=await invoke<T>("operate",{request:{action,device,settings}});
    busy=false;
    success(result);
  }catch(error){
    busy=false;
    if(action==="review") {
      form.querySelectorAll("button").forEach(b=>b.disabled=false);
      issue(error);
    }else failure(error,retry,back);
  }
}
const gib=(value:number|null)=>value==null?"unknown":(value/2**30).toFixed(1)+" GiB";
function welcome(){
  const selected=machine.profiles.find(p=>p.device===device);
  screen(0,machine.existing?"Existing Habitat found":"Bring Habitat to your computer",
    machine.existing?"Check the installed runtime and model-matched stores. Your settings and room history stay together.":"Habitat installs a private Python environment and inference packages on this computer.",
    selected?.installed?"Check runtime":"Install Habitat",install);
  add(main,"h2","Your computer");
  add(main,"code",machine.os+" · "+machine.arch+" · "+machine.cpu);
  add(main,"code",gib(machine.ram)+" RAM · "+gib(machine.available)+" available · "+gib(machine.disk)+" free on disk");
  if (!selected?.installed && machine.disk!=null && machine.disk<2**30) {
    tip("Space needed","Free at least 1 GiB for setup. The runtime and weights need additional space.");
    button(footer,"Check again",start);
    footer.querySelector<HTMLButtonElement>("button[type=submit]")!.disabled=true;
    return;
  }
  add(main,"h2","Inference runtime");
  for (const p of machine.profiles){
    radio("device",p.device,p.device==="cpu"?"CPU only":"NVIDIA CUDA",
      p.device==="cpu"?"Works without a CUDA driver. Responses may take longer.":"Requires a compatible NVIDIA driver. Habitat checks the GPU after installation.",
      p.installed?"Installed":"Candidate",p.device===device,()=>{device=p.device;welcome();});
  }
  if(!selected){failure("No runtime recipe is bundled for this architecture.",start);return;}
  tip("Local storage",machine.path);
  add(main,"p","These runtime profiles are under evaluation. Allow several GB for dependencies. Model weights download separately after review. Training is disabled.");
}
function install(){
  const installed=machine.profiles.find(p=>p.device===device)?.installed;
  run<Report>(installed?"inspect":"install",null,result=>{
    report=result;
    if(result.existing){
      summary=result.existing;
      if(device!==summary.device) {
        device=summary.device;
        if(machine.profiles.some(p=>p.device===device && p.installed)) install();
        else welcome();
      }else if(result.confirm){
        screen(4,"Existing Habitat found","Review the saved room and sharing permissions before the agents wake.","Use existing configuration",launch,welcome);
        add(main,"h2",summary.model);
        add(main,"code",[summary.device.toUpperCase(),summary.dtype,summary.names.join(", ")].join(" · "));
        tip(...sharing[summary.sharing] as [string,string]);
        add(main,"p","Habitat keeps the existing configuration and stores. Training is disabled.");
      }else launch();
      return;
    }
    model=report.profile.name;
    count=device==="cuda" && !machine.os.startsWith("Windows") ? 2 : 1;
    hardware();
  },install,welcome);
}
function hardware(){
  const p=report.profile;
  screen(1,"Check your hardware","The inference packages loaded and the tensor check passed. Model compatibility is checked when the weights load.","Continue",models,welcome);
  radio("hardware",device,device==="cpu"?"CPU only":"NVIDIA CUDA",device==="cpu"?machine.cpu:gib(p.vram*2**30)+" GPU memory","Detected",true,()=>{});
  if(p.mps_detected) add(main,"p","Metal is available. This profile uses CPU while MPS is under evaluation.");
  add(main,"h2","Habitat preset");
  add(main,"code",p.name+" · "+p.dtype+" · "+p.context_tokens.toLocaleString()+" context tokens");
  tip("Before you choose",device==="cpu"?"Allow extra time for the first wake. A smaller model can reduce memory use.":"Check model access and memory. To use CPU, go back and choose CPU only.");
}
function models(){
  const {profile:p,cached,light}=report;
  screen(2,"Choose a model","All agents share these base weights. Cached files may need additional downloads.","Continue",agents,hardware);
  for(const id of new Set([p.name,light,...cached])){
    if(!id) continue;
    radio("model",id,id,cached.includes(id)?"Weights found locally":"Download from Hugging Face",
        id===p.name?"Preset":id===light?"Lightweight":"Cached",model===id,()=>{model=id;models();});
  }
  radio("model","custom","Custom Hugging Face model","Enter the exact owner and repository name.","Custom",!model,()=>{model="";models();});
  if(!model) field("Hugging Face model ID",custom,value=>custom=value).focus();
  tip("Model access","Use a public model with Safetensors weights. Check the license first. Restricted models require access and may fail to download.");
  add(main,"code",device.toUpperCase()+" · "+p.context_tokens.toLocaleString()+" context tokens · up to "+p.max_new_tokens+" new tokens");
}
function agents(){
  screen(3,"Name your agents","Choose one to three agents. Each name identifies a separate memory and transcript folder.","Continue",validate,models);
  add(main,"small","Number of agents");
  const group=add(main,"div");
  group.className="counts";
  for (const n of [1,2,3]){
    const option=button(group,String(n),()=>{count=n;agents();});
    option.setAttribute("aria-pressed",String(n===count));
    option.setAttribute("aria-label",n===1?"1 agent":n+" agents");
  }
  names.slice(0,count).forEach((name,i)=>field("Agent "+(i+1),name,v=>names[i]=v));
  tip("Naming rules","Start with a letter. Use lowercase letters, numbers, hyphens or underscores. Names must be unique.");
}
function validate(){
  run<Review>("review",{names:names.slice(0,count),model:model||custom.trim(),sharing:consent||"off"},result=>{
    summary=result;
    review();
  },validate);
}
function review(){
  screen(4,"Review your configuration","Confirm the model, agents and sharing settings before Habitat creates the room.","Initialize Habitat",create,agents);
  add(main,"h2",summary.model);
  add(main,"code",[summary.device.toUpperCase(),summary.dtype,summary.context.toLocaleString()+" context tokens",summary.names.join(", ")].join(" · "));
  add(main,"code","Training disabled · "+gib(machine.disk)+" free at last check");
  add(main,"small","Modulo Commons");
  for (const [key,[title,detail]] of Object.entries(sharing)){
    radio("sharing",key,title,detail,key==="public"?"Public":"",key===consent,()=>{consent=key as Sharing;});
  }
  tip("Download and start","Habitat downloads missing model files into its local cache. The first wake can take several minutes. Agents wake automatically after launch.");
}
function create(){
  if(!consent) return;
  summary.sharing=consent;
  run<Review>("create",summary,result=>{
    summary=result;
    machine.existing=true;
    launch();
  },create,review);
}
function launch(){
  run("serve",summary,()=>{},launch,start);
}
async function start(){
  try{
    machine=await invoke<Machine>("hardware");
    const saved=machine.profiles.find(p=>p.installed);
    device=saved?.device??"cpu";
    if(machine.existing && saved) install();
    else welcome();
  }catch(e){failure(e,start);}
}
listen<Progress>("progress",event=>progress(event.payload)).then(start).catch(e=>failure(e,start));

const $ = (q, root = document) => root.querySelector(q);
const $$ = (q, root = document) => [...root.querySelectorAll(q)];
const state = { tasks: [], presets: {}, task: null };
const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function notice(message, kind, timeout) {
  const box = $("#notice");
  box.textContent = message;
  box.className = "notice " + (kind || "info");
  if (timeout) setTimeout(() => box.classList.add("hidden"), timeout);
}
function title(id) { return id.replace(/^Mjlab-/, "").replaceAll("-", " "); }
function description(task) {
  if (task.task_id.includes("SO101")) return "LeRobot SO-ARM101 · simulated cube reach, grasp, and lift.";
  if (task.task_id.includes("Lift-Cube-Yam")) return "I2RT YAM arm · cube lifting with state observations.";
  if (task.task_id.includes("Velocity")) return "Velocity tracking task registered by mjlab.";
  if (task.task_id.includes("Cartpole")) return "Classic control task for a lightweight runner check.";
  return "Registered mjlab manipulation task.";
}
function selectTask() {
  const select = $("#task-select");
  const ordered = [...state.tasks].sort((a,b) => {
    const p = (x) => x.task_id.includes("SO101") ? 0 : x.task_id.includes("Lift-Cube-Yam") ? 1 : 2;
    return p(a)-p(b) || a.task_id.localeCompare(b.task_id);
  });
  select.innerHTML = '<option value="">Choose a simulation task</option>' + ordered.map(t => '<option value="' + esc(t.task_id) + '">' + esc(title(t.task_id)) + '</option>').join("");
  const preferred = ordered.find(t => t.task_id.includes("SO101")) || ordered[0];
  if (preferred) select.value = preferred.task_id;
  renderTask();
}
function renderTask() {
  state.task = state.tasks.find(t => t.task_id === $("#task-select").value) || null;
  const t = state.task;
  if (!t) {
    $("#task-facts").innerHTML = "";
    $("#reward-list").innerHTML = '<div class="empty-state">Choose a task to load its reward terms.</div>';
    $("#reward-count").textContent = "—";
    return;
  }
  const p = t.ppo_defaults || {};
  const facts = [t.task_id.includes("SO101") ? "SO-ARM101" : "MJLAB TASK", t.rewards.length + " reward terms", t.episode_length_s + "s episode", (p.steps_per_env || "?") + " rollout steps/env"];
  $("#task-facts").innerHTML = facts.map((x,i) => '<span class="fact-pill ' + (i===0 && t.task_id.includes("SO101") ? "arm" : "") + '">' + esc(x) + "</span>").join("");
  $("#task-help").textContent = description(t);
  $("#reward-count").textContent = String(t.rewards.length);
  $("#reward-list").innerHTML = t.rewards.map((r,i) =>
    '<div class="reward-row"><input class="reward-toggle" type="checkbox" id="reward-enabled-' + i + '" data-reward="' + esc(r.name) + '" ' + (r.enabled ? "checked" : "") + ' aria-label="Enable ' + esc(r.name) + '">' +
    '<label class="reward-name" for="reward-enabled-' + i + '">' + esc(r.name) + '</label><div class="reward-weight"><label for="reward-weight-' + i + '">Weight</label>' +
    '<input id="reward-weight-' + i + '" type="number" step="any" min="-1000" max="1000" value="' + esc(r.weight) + '" data-weight="' + esc(r.name) + '" aria-label="' + esc(r.name) + ' weight"></div></div>'
  ).join("");
  [["learning-rate","learning_rate"],["gamma","gamma"],["clip-range","clip_range"],["entropy-coef","entropy_coef"],["epochs","epochs"],["minibatches","minibatches"],["steps-per-env","steps_per_env"]].forEach(([id,key]) => {
    $("#" + id).placeholder = "Task default: " + (p[key] == null ? "mjlab" : p[key]);
  });
  $("#network-layers").placeholder = "Task default: " + ((p.actor_layers || []).join(", ") || "mjlab");
  $("#episode-length").placeholder = "Task default: " + t.episode_length_s + "s";
  const scales = Object.values(t.actions || {}).map(a => a.scale);
  const perJoint = scales.some(s => s && typeof s === "object");
  $("#action-scale-field").classList.toggle("hidden", perJoint);
  $("#action-scale-help").textContent = perJoint ? "This robot has per-joint scales; task defaults are preserved." : "Optional override for a scalar action scale.";
}
function applyPreset(name) {
  const p = state.presets[name]; if (!p) return;
  $("#total-steps").value = p.total_steps; $("#num-envs").value = p.num_envs;
  $$(".preset").forEach(b => b.classList.toggle("active", b.dataset.preset === name));
}
function addNumber(payload,id,key) { const v=$("#"+id).value.trim(); if(v!=="") payload[key]=Number(v); }
function payload() {
  const out = {task_id:$("#task-select").value,algorithm:"ppo",total_steps:Number($("#total-steps").value),num_envs:Number($("#num-envs").value),
    num_runs:Number($("#num-runs").value),models_per_run:Number($("#models-per-run").value),visualization:$("#visualization").checked?"on":"off",
    rewards:$$(".reward-row").map(row=>({name:$("[data-reward]",row).dataset.reward,enabled:$("[data-reward]",row).checked,weight:Number($("[data-weight]",row).value)}))};
  [["learning-rate","learning_rate"],["gamma","gamma"],["clip-range","clip_range"],["entropy-coef","entropy_coef"],["epochs","epochs"],["minibatches","minibatches"],["steps-per-env","steps_per_env"],["episode-length","episode_length_s"],["action-scale","action_scale"]].forEach(x=>addNumber(out,x[0],x[1]));
  const layers=$("#network-layers").value.trim(); if(layers) out.network_layers=layers.split(",").map(x=>Number(x.trim()));
  return out;
}
async function launch(e) {
  e.preventDefault(); if(!$("#experiment-form").reportValidity()) return;
  const btn=$("#launch-button"); btn.disabled=true; $("span:first-child",btn).textContent="Adding to queue…";
  try {
    const res=await fetch("/experiments",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload())});
    const data=await res.json(); if(!res.ok) throw new Error(data.detail||"Could not create experiment.");
    notice("Experiment " + data.id.slice(0,8) + " queued." + (data.warnings&&data.warnings.length ? " " + data.warnings.join(" ") : ""),"success",7000);
    await refreshRuns();
  } catch(err) { notice(err.message,"error"); }
  finally {btn.disabled=false;$("span:first-child",btn).textContent="Launch experiment";}
}
function renderRuns(experiments) {
  $("#run-count").textContent=experiments.length;
  if(!experiments.length){$("#runs-list").innerHTML='<div class="empty-state"><div class="empty-orbit">◎</div><b>No experiments yet</b><span>Your launched runs will appear here.</span></div>';return;}
  $("#runs-list").innerHTML=experiments.slice(0,12).map(exp=>{
    const cfg=exp.config||{}, active=["queued","running"].includes(exp.status);
    const runs=(exp.runs||[]).map(run=>'<div class="run-item"><div class="run-top"><span class="run-name">Run '+esc(run.run_index)+' · seed '+esc(run.seed)+'</span><span class="status '+esc(run.status)+'">'+esc(run.status)+'</span></div>'+
      '<div class="run-meta">exit '+esc(run.exit_code==null?"—":run.exit_code)+' · '+esc(run.directory||"")+'</div>'+
      (run.error_lines&&run.error_lines.length?'<button class="run-action details-toggle" data-target="detail-'+esc(run.id)+'">View output</button><div class="run-detail" id="detail-'+esc(run.id)+'">'+esc(run.error_lines.join("\n"))+"</div>":"")+"</div>").join("");
    return '<article class="experiment-card"><div class="run-top"><span class="run-name">'+esc(title(cfg.task_id||exp.id))+'</span><span class="status '+esc(exp.status)+'">'+esc(exp.status)+'</span></div>'+
      '<div class="run-meta">'+Number(cfg.total_steps||0).toLocaleString()+' steps · '+esc(cfg.num_envs||"?")+' envs · '+esc(exp.id.slice(0,8))+'</div>'+runs+
      '<div class="run-actions"><button class="run-action metrics-toggle" data-id="'+esc(exp.id)+'">Metrics</button>'+
      (active?'<button class="run-action stop" data-stop="'+esc(exp.id)+'">Stop run</button>':"")+'</div><canvas class="metric-spark hidden" id="metrics-'+esc(exp.id)+'" height="46"></canvas></article>';
  }).join("");
}
async function refreshRuns() {
  try { const r=await fetch("/experiments"); if(!r.ok) throw Error(); renderRuns(await r.json()); }
  catch {$("#runs-list").innerHTML='<div class="empty-state"><b>Could not load experiments</b><span>Check that the API is running.</span></div>';}
}
function plot(canvas, rows) {
  const values=rows.map(r=>Number(r.mean_reward??r.reward)).filter(Number.isFinite),ctx=canvas.getContext("2d");
  if(values.length<2){ctx.fillStyle="#919b8e";ctx.font="10px sans-serif";ctx.fillText(values.length?"Need more points to draw a trend.":"No stdout metrics parsed for this run yet.",4,25);return;}
  const w=canvas.clientWidth,h=canvas.height;canvas.width=w*devicePixelRatio;ctx.scale(devicePixelRatio,devicePixelRatio);
  const lo=Math.min(...values),span=Math.max(...values)-lo||1;ctx.strokeStyle="#64836a";ctx.lineWidth=2;ctx.beginPath();
  values.forEach((v,i)=>{const x=3+(w-6)*i/(values.length-1),y=h-5-(h-10)*(v-lo)/span;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
}
async function runAction(e) {
  const stop=e.target.closest("[data-stop]");
  if(stop){stop.disabled=true;try{const r=await fetch("/experiments/"+encodeURIComponent(stop.dataset.stop)+"/stop",{method:"POST"}),d=await r.json();if(!r.ok)throw Error(d.detail);notice("Stop requested. The training process is being terminated.","info",5000);await refreshRuns();}catch(err){notice(err.message,"error");}return;}
  const details=e.target.closest(".details-toggle");if(details)$("#"+CSS.escape(details.dataset.target))?.classList.toggle("open");
  const metric=e.target.closest(".metrics-toggle");if(metric){const canvas=$("#metrics-"+CSS.escape(metric.dataset.id));canvas.classList.toggle("hidden");if(canvas.classList.contains("hidden"))return;try{const r=await fetch("/experiments/"+encodeURIComponent(metric.dataset.id)+"/metrics");plot(canvas,await r.json());}catch{plot(canvas,[]);}}
}
async function init() {
  $$(".tab").forEach(tab=>tab.addEventListener("click",()=>{
    $$(".tab").forEach(t=>{const yes=t===tab;t.classList.toggle("active",yes);t.setAttribute("aria-selected",String(yes));});
    $$("[data-panel]").forEach(p=>p.classList.toggle("hidden",p.dataset.panel!==tab.dataset.tab));
  }));
  $("#task-select").addEventListener("change",renderTask);
  $$(".preset").forEach(b=>b.addEventListener("click",()=>applyPreset(b.dataset.preset)));
  $("#experiment-form").addEventListener("submit",launch);$("#refresh-button").addEventListener("click",refreshRuns);$("#runs-list").addEventListener("click",runAction);
  try {
    const pair=await Promise.all([fetch("/tasks"),fetch("/presets")]);if(!pair[0].ok)throw Error("Task registry returned "+pair[0].status);
    state.tasks=await pair[0].json();state.presets=await pair[1].json();$("#api-state").textContent=state.tasks.length+" tasks ready";selectTask();
  } catch(err) {$("#api-state").textContent="API unavailable";$("#task-select").innerHTML='<option value="">mjlab task registry unavailable</option>';notice("Could not load mjlab tasks: "+err.message,"error");}
  await refreshRuns();setInterval(refreshRuns,4000);
}
init();

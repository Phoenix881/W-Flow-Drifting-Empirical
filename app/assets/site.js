const endpoint = "/lab-api";
const names = {wflow: "W-Flow", drifting: "Drifting", both: "Compare both"};
const integer = new Intl.NumberFormat("en-US");
const shown = (x, digits = 3) => x === undefined || x === null || x === "" || !Number.isFinite(Number(x)) ? "—" : Number(x).toFixed(digits);
const pct = (x, digits = 1) => shown(x === "" || x == null ? null : 100 * Number(x), digits).replace(/^([^—]+)$/, "$1%");
const num = (n) => n == null ? "—" : integer.format(n);
const evidence = (name) => endpoint + "/evidence/" + name;

function el(tag, css = "", value = "") {
  const node = document.createElement(tag);
  if (css) node.className = css;
  if (value !== "") node.textContent = value;
  return node;
}
function action(label, secondary = false) {
  const node = el("button", "button " + (secondary ? "secondary" : "primary"), label);
  node.type = "button";
  return node;
}
function anchor(label, href, filename) {
  const node = el("a", "download", label);
  node.href = href;
  if (filename) node.download = filename;
  return node;
}
function methodLabel(method) {
  const node = el("span", "method-label " + method);
  node.append(el("i"), names[method]);
  return node;
}
function labeled(label, control) {
  const node = el("label");
  node.append(el("span", "", label), control);
  return node;
}
function select() { return el("select"); }
function choices(input, items, fallback) {
  const previous = input.value;
  input.replaceChildren(...items.map(([value, text]) => new Option(text, value)));
  input.value = items.some(([k]) => String(k) === previous) ? previous : String((items.some(([k]) => k === fallback) ? fallback : items[0]?.[0]) ?? "");
  input.disabled = !items.length;
}
function sortedValues(items, key, order = (a,b) => a-b) {
  return [...new Set(items.map(x => x[key]))].sort(order);
}
function table(headers, rows) {
  if (!rows.length) return el("p", "note", "Recorded measurements are unavailable for this selection.");
  const wrap = el("div", "table-wrap");
  wrap.tabIndex = 0;
  const t = el("table");
  const head = t.createTHead().insertRow();
  for (const label of headers) {
    const th = el("th", "", label);
    th.scope = "col";
    head.append(th);
  }
  const body = t.createTBody();
  for (const row of rows) for (const [index, value] of row.entries()) {
    if (index === 0) body.insertRow();
    const cell = body.rows[body.rows.length-1].insertCell();
    if (value instanceof Node) cell.append(value);
    else cell.textContent = value ?? "—";
  }
  wrap.append(t);
  return wrap;
}
function factList(facts) {
  const list = el("div", "metadata");
  for (const [label, value] of facts) {
    const item = el("div");
    item.append(el("strong", "", label + " "), String(value ?? "—"));
    list.append(item);
  }
  return list;
}
async function json(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The local service could not complete the request.");
  return data;
}

function plotReference(canvas, points) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  const sx = x => w/2 + 28*x, sy = y => h/2 - 26*y;
  ctx.fillStyle = "#f7faf8"; ctx.fillRect(0,0,w,h);
  ctx.lineWidth = 1; ctx.strokeStyle = "#dbe8e1";
  for (let n=-4; n<=4; n+=2) {
    ctx.beginPath(); ctx.moveTo(sx(n),24); ctx.lineTo(sx(n),h-26); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(26,sy(n)); ctx.lineTo(w-26,sy(n)); ctx.stroke();
  }
  const centers = Array.from({length:8},(_, i) => [4*Math.cos(i*Math.PI/4),4*Math.sin(i*Math.PI/4)]);
  for (const [x,y] of points) {
    let nearest = 0, distance = Infinity;
    for (const [i,[a,b]] of centers.entries()) {
      const d = (x-a)**2+(y-b)**2;
      if (d<distance) {distance=d; nearest=i;}
    }
    ctx.fillStyle = nearest >= 6 ? "rgba(174,82,120,.48)" : "rgba(22,116,104,.37)";
    ctx.beginPath(); ctx.arc(sx(x),sy(y),2.25,0,2*Math.PI); ctx.fill();
  }
  for (const [i,[x,y]] of centers.entries()) {
    ctx.strokeStyle = i>=6 ? "#aa557b" : "#568275";
    ctx.setLineDash([4,4]); ctx.beginPath(); ctx.ellipse(sx(x),sy(y),30,28,0,0,2*Math.PI); ctx.stroke();
  }
  ctx.setLineDash([]); ctx.fillStyle = "#526664"; ctx.font = "13px sans-serif";
  ctx.fillText("Coordinate 1",w-107,h-11); ctx.fillText("Coordinate 2",13,21);
  if (!points.length) ctx.fillText("Frozen target draws unavailable", w/2-85, h/2-8);
}

const mnistReport = m => m.frozen.result ?? m.frozen;
function frozenHeading(output, selected) {
  output.replaceChildren();
  if (!selected.length) {
    output.append(el("p","note","No checkpoint or recorded evaluation for this selection."));
    return;
  }
  const lab = selected[0].lab, fig = el("div","frozen-panel");
  fig.append(el("h3","","Recorded evaluation"));
  if (lab === "synthetic") {
    fig.append(el("p","note","Run-level frozen reference metrics. Recovery 1 means the reference mass is recovered. Gate recovery uses the real gate-accepted mass in its denominator."));
    fig.append(table(["Method","Draws","Raw recovery","Gate recovery","Rejected","TV","Full-space SW1"],
      selected.map(m => {const r=m.frozen; return [methodLabel(m.method), num(r.n), shown(r.recovery), shown(r.gate_recovery), pct(r.rejection), shown(r.tv), shown(r.sw1)];})));
    const aggregates = el("p","note","Seed means and sample SD are in Research Results.");
    fig.append(aggregates);
  } else if (lab === "image") {
    fig.append(el("p","note",(selected[0].split==="test" ? "Official test reference" : "Validation reference") + " · independent evaluator · EMA for V2, ordinary for M4. Reader labels and confidence are proxies."));
    fig.append(imageTable(selected));
  } else {
    const m = selected[0], source = m.split === "test" ? "Official test" : "Validation subjects";
    fig.append(el("p","note",source + " · balanced reference · EMA weights. Action labels are reader predictions. Static and flicker thresholds can pass visually implausible clips."));
    fig.append(videoTable(selected));
  }
  for (const m of selected) {
    const info = el("details");
    info.append(el("summary","",names[m.method] + " checkpoint and provenance"));
    const elapsed = m.elapsed.training_seconds;
    info.append(factList([
      ["Run ID", m.run_id], ["Checkpoint", num(m.step) + " updates · " + m.phase],
      ["Training seed", m.training_seed], ["Evaluation seed (latent)", m.evaluation_latent],
      ["Evaluation seed (reference)", m.evaluation_data], ["Weights", m.weights.join(", ")],
      ["Latent", "standard normal · " + m.latent_dim + " dimensions"], ["Sample shape", m.output_shape.join(" × ")],
      ["Training", [m.training_hardware,m.training_device,m.precision].filter(Boolean).join(" · ")],
      ["Representation", m.representation], ["Parameters", num(m.parameters)], 
      ["Training time in source stage", shown(elapsed,2) + " s"], ["SHA-256 (" + m.checksum_kind + ")", m.checksum]
    ]));
    fig.append(info);
  }
  output.append(fig);
}
function imageTable(models) {
  return table(["Variant","Method","Updates","Split","Draws","Feature Fréchet ↓","Class-prior TV ↓","Rejected ↓","Predicted classes"],
    models.map(m => {const q=mnistReport(m), g=q.generated;return [
      m.label,methodLabel(m.method),num(m.step),m.split,num(q.n),shown(q.feature_frechet,3),shown(g.tv_to_target,4),pct(g.rejected_fraction,2),num(g.presence)
    ];}));
}
function videoTable(models) {
  return table(["Method","Split","Clips","Composite ↓","Learned sliced W1 ↓","Action TV ↓","Variance ratio","Low confidence","Static / flicker"],
    models.map(m => {
      const q=m.frozen.metrics, g=q.generated;
      return [methodLabel(m.method),m.split,num(q.n),shown(q.selection_score,5),shown(q.learned?.sliced_w1,5),shown(q.learned?.tv,4),shown(q.learned?.diversity_ratio),
              pct(q.learned?.ambiguous_fraction,2),pct(g.static_fraction)+" / "+pct(g.flicker_fraction)];
    }));
}

const actionNames = {boxing:"Boxing", handclapping:"Hand clapping", handwaving:"Hand waving",
  jogging:"Jogging", running:"Running", walking:"Walking"};
const labelText = label => actionNames[label] ?? label;

function predictionsBlock(result, video) {
  const box=el("div","predictions prediction-summary");
  if (result.error) {
    box.append(el("p","notice",result.error));
    return box;
  }
  const n=result.samples.length;
  box.append(el("strong","",result.uncertain_count+" of "+n+" uncertain"),
    el("span","", " · confidence below "+pct(result.threshold,0)));
  if (video) {
    const list=el("div","frequencies");
    for (const [label,count] of Object.entries(result.counts)) {
      const row=el("span");
      row.append(labelText(label), el("b","",String(count)));
      list.append(row);
    }
    box.append(el("div","", "Predicted actions · all "+n+" clips"),list);
  }
  return box;
}

function player(item, description, filename) {
  const box=el("div","player"), links=el("div","clip-links");
  function fallback() {
    const img=el("img"); img.alt=description; img.src=item.gif;
    return img;
  }
  if (item.video) {
    const v=el("video");
    v.controls=true; v.loop=true; v.playsInline=true; v.muted=true;
    v.preload="metadata";
    v.setAttribute("aria-label",description);
    v.addEventListener("error",()=>v.replaceWith(fallback()),{once:true});
    v.src=item.video;
    box.append(v);
    const mp4=anchor("MP4",item.video,filename+".mp4");
    mp4.setAttribute("aria-label","Download "+description+" MP4");
    links.append(mp4);
  } else box.append(fallback());
  const gif=anchor("GIF",item.gif,filename+".gif");
  gif.setAttribute("aria-label","Download "+description+" GIF");
  links.append(gif);
  return {box, links};
}

function visualOutput(panel,m,data,output) {
  const video=data.lab==="video", predictions=output.predictions;
  const file=[m.method,m.step,data.weights,data.seed].join("-");
  const title=names[m.method]+" generated "+(video?"clip":"digit");
  const cards=el("div","sample-cards "+(video?"clips":"digits"));
  const compact=el("div","compact-gallery");
  const labels=el("div","predictions ordered-labels");
  for (const [i,item] of output.items.entries()) {
    const index=i+1, card=el("figure","sample-card");
    const description=title+" "+index;
    let links;
    if (video) {
      const play=player(item,description,file+"-"+index);
      card.append(play.box);
      links=play.links;
    } else {
      const img=el("img"); img.alt=description; img.src=item.image;
      card.append(img);
    }
    const sample=predictions.samples?.[i];
    const caption=el("figcaption");
    const row=el("div","sample-id");
    row.append(el("span","", "#"+index));
    if (links) row.append(links);
    caption.append(row);
    if (sample) {
      const prediction=el("span","predictions prediction");
      prediction.title="Classifier confidence "+pct(sample.confidence,5);
      const rounded=pct(sample.confidence,1);
      const value=sample.uncertain && rounded===pct(predictions.threshold,1) ? "<"+pct(predictions.threshold,0) : rounded;
      prediction.append(el("b","",labelText(sample.label)), " "+value);
      if (sample.uncertain) prediction.append(el("span","uncertain","Uncertain"));
      caption.append(prediction);
      const itemLabel=el("span");
      itemLabel.append("#"+index+" ",prediction.cloneNode(true));
      labels.append(itemLabel);
    }
    card.append(caption);
    cards.append(card);
  }
  if (video) {
    const gallery=player(output,title+" gallery",file+"-gallery");
    gallery.links.prepend("Download gallery ");
    compact.append(gallery.box,gallery.links);
  } else {
    const img=el("img"); img.src=output.image; img.alt=title+" gallery";
    compact.append(img);
  }
  compact.append(labels);
  panel.append(predictionsBlock(predictions,video),cards,compact);
  if (video) {
    panel.append(el("p","mono-data",m.output_shape.join(" × ")+" · "+output.fps+" fps · "+shown(output.span_seconds,2)+" s first to last"));
  } else panel.append(anchor("Download PNG gallery",output.image,file+".png"));
  if (!predictions.error) panel.append(el("p","mono-data","Classifier "+shown(predictions.classifier_ms,2)+" ms · setup "+shown(predictions.prepare_ms,1)+" ms"));
}

function viewControls(live, lab) {
  let mode="cards";
  const toolbar=el("div","view-controls"), buttons=el("div","view-buttons");
  const show=el("input"); show.type="checkbox"; show.checked=true;
  const toggle=labeled("Show predictions",show);
  toggle.className="pilot-toggle";
  const note=el("p","note","The independent "+(lab==="video"?"action CNN":"digit reader")+
    " predicts labels after generation. Confidence is its top class probability. Generated samples have no ground-truth labels. The generator receives only noise.");
  const update=()=>{
    live.querySelectorAll("video").forEach(v=>{if (v.closest(mode==="cards"?".compact-gallery":".sample-cards")) v.pause();});
    live.querySelectorAll(".sample-cards").forEach(node=>node.hidden=mode!=="cards");
    live.querySelectorAll(".compact-gallery").forEach(node=>node.hidden=mode!=="compact");
    live.querySelectorAll(".predictions").forEach(node=>node.hidden=!show.checked);
    buttons.querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(mode===b.dataset.view)));
  };
  for (const [key,text] of [["cards","Individual"],["compact","Compact gallery"]]) {
    const b=action(text,true); b.dataset.view=key;
    b.addEventListener("click",()=>{mode=key;update();});
    buttons.append(b);
  }
  show.addEventListener("change",update);
  toolbar.append(buttons,toggle);
  live.before(toolbar,note);
  update();
  return update;
}

function validationGallery() {
  const box=el("details","reference-gallery");
  box.append(el("summary","","Real KTH examples · six actions"));
  box.addEventListener("toggle",async()=>{
    if (!box.open || box.dataset.loaded) return;
    box.dataset.loaded="true";
    const note=el("p","note","Loading verified reference clips…");
    box.append(note);
    try {
      const clips=await json(endpoint+"/references");
      if (!clips.length) {
        const source = el("a", "", "View the six examples on the KTH website");
        source.href = "https://www.csc.kth.se/cvap/actions/";
        source.target = "_blank";
        source.rel = "noopener noreferrer";
        note.textContent = "KTH hosts the original recordings for non-commercial use. ";
        note.append(source);
        return;
      }
      note.textContent="Real recordings from validation subjects. Captions are dataset labels. These clips are separate from generated samples and the official test set.";
      const grid=el("div","reference-grid");
      for (const clip of clips) {
        const figure=el("figure"), img=el("img");
        img.src=clip.gif; img.alt="Real validation clip of "+labelText(clip.label);
        figure.append(img,el("figcaption","",labelText(clip.label)));
        grid.append(figure);
      }
      box.append(grid);
    } catch (error) { note.textContent=error.message; }
  });
  return box;
}

function setupLab(root, lab, allModels) {
  const form = el("form","controls"), workbench = el("section","workbench");
  const live = el("div","live-content"), recorded = el("div"), error = el("p","notice");
  const status = el("span","pill","CPU inference"), head = el("header");
  live.setAttribute("aria-live","polite");
  error.setAttribute("role","alert"); error.hidden = true;
  head.append(el("h3","","Generated samples"),status);
  workbench.append(head, live, error, recorded);
  const refreshView=lab==="synthetic"?()=>{}:viewControls(live,lab);
  if (lab==="video") workbench.append(validationGallery());
  const formHeader = el("header"); formHeader.append(el("h3","","Generation settings")); form.append(formHeader);
  root.append(form, workbench);
  const production = allModels.some(m => m.lab==="video" && m.phase==="production");
  const pilot = document.createElement("input");
  pilot.type = "checkbox";
  if (lab==="video" && allModels.some(m=>m.lab==="video" && m.phase==="pilot")) {
    const toggle = labeled("Enable development pilots", pilot);
    toggle.classList.add("pilot-toggle");
    form.append(toggle);
  }

  const inputs = {};
  function field(key, label) {
    const input = select();
    input.name = key;
    inputs[key] = input;
    form.append(labeled(label,input));
  }
  field("method","Method");
  choices(inputs.method,[["both","Compare both"],["wflow","W-Flow"],["drifting","Drifting"]]);
  if (lab==="synthetic") {
    field("target","Combined minority prior"); field("dimension","Ambient dimension");
    field("batch","Training batch size"); field("training_seed","Training seed");
  } else {field("variant","Model version");}
  field("step","Checkpoint update");
  if (lab!=="synthetic") field("weights","Weights");

  const seed = document.createElement("input");
  Object.assign(seed,{type:"number",name:"seed",value:"4226",min:"0",max:"4294967295",required:true});
  const random = action("Randomize",true);
  random.addEventListener("click",() => { seed.value = crypto.getRandomValues(new Uint32Array(1))[0]; });
  const seedRow = el("div","seed-control");
  seedRow.append(seed,random); form.append(labeled("Generation seed",seedRow));
  const count = document.createElement("input");
  Object.assign(count,{type:"number",name:"count",required:true,min:lab==="synthetic"?"256":"1",
    max:{synthetic:"4096",image:"64",video:"8"}[lab],value:{synthetic:"1024",image:"16",video:"2"}[lab]});
  form.append(labeled("Samples",count));
  const submit = action("Generate samples"); submit.type="submit";
  const resample = action("Resample",true);
  form.append(submit,resample);
  const hint = el("p","note",lab==="synthetic" ? "The plot shows the first two informative coordinates. Zero rare-mode draws in a small sample do not establish absence."
    : "Generation is unconditional. Matched methods share the same latent draws.");
  form.append(hint);
  let selected = [], busy = false;

  function update() {
    let options = allModels.filter(m => m.lab===lab && (lab!=="video" || (pilot.checked ? m.phase==="pilot" : m.phase==="production")));
    const method = inputs.method.value;
    if (method==="both") options=options.filter(m=>options.some(other=>other.method!==m.method &&
      ["variant","target","dimension","batch","training_seed","step","latent_dim"].every(key=>m[key]===other[key])));
    else options=options.filter(m=>m.method===method);
    const keys = lab==="synthetic" ? ["target","dimension","batch","training_seed","step"] : ["variant","step"];
    const defaults = {target:.25,dimension:2,batch:64,training_seed:11,variant:options.find(m=>m.preferred)?.variant ?? (lab==="image"?"m4":"kth-production")};
    for (const key of keys) {
      const values = sortedValues(options,key,key==="variant"?(a,b)=>a.localeCompare(b):undefined);
      const display = key==="target" ? x=>pct(x,x<.01?1:0) : key==="step" ? num
        : key==="variant" ? x=>options.find(m=>m.variant===x).label : String;
      choices(inputs[key],values.map(value=>[value,display(value)]),key==="step"?values.at(-1):defaults[key]);
      options=options.filter(m=>String(m[key])===inputs[key].value);
    }
    if (inputs.weights) {
      const weights = options[0]?.weights.filter(w=>options.every(m=>m.weights.includes(w))) ?? [];
      choices(inputs.weights,weights.map(w=>[w,w==="ema"?"EMA":"Ordinary"]));
    }
    if (lab==="video") {
      const message = document.getElementById("video-status");
      message.textContent = pilot.checked
        ? "Development pilots are enabled. These clips may contain moving patches with ambiguous actions."
        : production ? "Production · "+(options[0]?.split==="test"?"official held-out test":"validation")+
          " report below. Motion and classifier confidence alone cannot establish action recognizability."
        : "KTH production checkpoints have not been imported. Enable development pilots to generate clearly labeled experimental clips.";
    }
    selected = options.sort((a,b)=>a.method==="wflow" && b.method!=="wflow"?-1:a.method===b.method?0:1);
    submit.disabled = resample.disabled = !selected.length || busy;
    error.hidden = true;
    const empty = el("div","empty");
    empty.append(el("strong","",selected.length?"Ready to generate":"Checkpoint unavailable"),
      el("span","",selected.length?"Choose a seed and select Generate samples.":"Adapt the selection or import the missing checkpoint."));
    live.replaceChildren(empty);
    frozenHeading(recorded,selected);
  }
  for (const input of [...Object.values(inputs),pilot]) input.addEventListener("change",()=>{
    if (input===inputs.variant && inputs.weights) inputs.weights.value="";
    update();
  });
  form.addEventListener("submit",async event=>{
    event.preventDefault();
    if (busy || !selected.length) return;
    const active = [...selected];
    busy = true;
    submit.disabled=resample.disabled=true;
    status.textContent="Generating…";
    error.hidden=true;
    const loading = el("div","empty","Running the selected checkpoints on CPU…");
    live.replaceChildren(loading);
    try {
      const data = await json(endpoint+"/generate",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({ids:active.map(m=>m.id),seed:Number(seed.value),count:Number(count.value),weights:inputs.weights?.value??"ordinary",device:"cpu"})});
      if (active.map(m=>m.id).join() !== selected.map(m=>m.id).join() || data.weights!==(inputs.weights?.value??"ordinary")) return;
      const grid = el("div","media-grid"+(active.length===1?" single":""));
      const summary = el("p","note",num(data.count)+" samples · seed "+data.seed+" · "+data.weights.toUpperCase()+
        " · encoding "+shown(data.render_ms,1)+" ms · server request "+shown(data.total_ms,1)+" ms");
      live.replaceChildren();
      if (data.plot) {
        const plot=el("img","live-plot"); plot.src=data.plot;
        plot.alt="Target and generated scatterplots on matched axes. Rose rings mark designated minority modes.";
        live.append(plot,el("p","note","Crosses show target centers. Dashed circles mark the frozen 99% within-mode fidelity gate. Rose identifies designated minority modes."));
      }
      for (const output of data.series) {
        const m=active.find(v=>v.id===output.id), panel=el("div","media-panel");
        panel.append(methodLabel(m.method));
        if (m.phase==="pilot") panel.append(el("span","pill","Development pilot"));
        if (output.items) visualOutput(panel,m,data,output);
        panel.append(el("p","mono-data","Generator "+shown(output.forward_ms,2)+" ms forward · setup "+
          shown(output.prepare_ms,1)+" ms · "+num(output.parameters)+" parameters"));
        grid.append(panel);
      }
      live.append(grid,summary);
      refreshView();
      status.textContent="CPU inference";
    } catch (err) {
      live.replaceChildren();
      error.textContent=err.message; error.hidden=false;
    } finally {
      status.textContent="CPU inference";
      busy=false;
      submit.disabled=resample.disabled=!selected.length;
    }
  });
  resample.addEventListener("click",()=>{random.click();form.requestSubmit();});
  update();
}

function figures(data, numbers) {
  return data.figures.filter(f=>numbers.includes(f.id.slice(0,2))).map(f=>{
    const box=el("details","research-figure");
    box.append(el("summary","",f.title));
    box.addEventListener("toggle",()=>{
      if (box.open && !box.querySelector("img")) {
        const img=el("img"); img.src=evidence(f.id); img.alt=f.title+" — frozen M3 report figure";
        box.append(img,anchor("Open original PNG",evidence(f.id)));
      }
    });
    return box;
  });
}
function downloadSources(data, keys) {
  const nav=el("div","source-links");
  for (const key of keys.filter(k=>data.tables.includes(k))) nav.append(anchor(key+".csv",evidence(key),key+".csv"));
  return nav;
}
function meanSD(summary, condition, metric) {
  const row=summary.find(r=>r.dimension==condition.d && r.batch==condition.b && r.target==condition.m
    && r.method===condition.method && r.metric===metric);
  if (!row || !row.mean) return "—";
  return shown(row.mean) + (Number(row.n_seeds)>1 && row.sample_sd ? " ± "+shown(row.sample_sd):"");
}
function visualCompute(section, data) {
  if (!data) return;
  const training=[], inference=[], caps=[];
  for (const [key,study,title,chip] of [["mnist","mnist-6000","MNIST M4","M6"],
       ["mnist_v2","mnist-v2-95000","MNIST V2","M4"],["kth_v2","kth-v2-90000","KTH V2","M6"]]) {
    const cost=data.costs[key], step=cost.selected??6000;
    const cap=cost.common_wall_cap_s ?? Math.max(...Object.values(cost.common).map(r=>r.active_wall_seconds));
    for (const method of ["wflow","drifting"]) {
      const run=cost.methods[method], mem=run.resources;
      training.push([title,methodLabel(method),chip,num(cost.selected?100000:6000),num(mem.parameters),
        shown(run.seconds.training_seconds,1),shown(run.seconds.wall_seconds,1),
        [mem.process_high_water_rss_bytes,mem.mps_allocated_bytes,mem.mps_driver_bytes].map(n=>shown(n/1048576,1)).join(" / ")]);
      const k=cost.latest_under_cap?.[method]??cost.common[method].step;
      const score=cost.candidates?.[k][method].score??cost.common[method].feature_frechet;
      caps.push([title,methodLabel(method),shown(cap,2),num(k),shown(score,4)]);
      const times=data.timing.records.filter(t=>t.study===study && t.method===method);
      const one=times.find(t=>t.shape[0]===1), eight=times.find(t=>t.shape[0]===8);
      inference.push([title,methodLabel(method),num(step),shown(1000*one.median_s,2),
        shown(1000*eight.median_s,2),shown(eight.outputs_per_s,0)]);
    }
  }
  const more=el("details");
  more.append(el("summary","","Common elapsed-time budgets"),table(["Study","Method","Cap s","Updates","Score ↓"],caps),
    el("p","","Latest available validation measurement under the shorter endpoint time. M4 uses active evaluation times, V2 retained states every 5k with earlier stages included. Scores use digit feature Fréchet on 500 draws or the KTH composite on 96. Compare within a study only."));
  section.append(el("h3","","Visual training · cumulative budgets"),
    table(["Study","Method","Apple chip","Updates","Parameters","Training s","Wall s","RSS / MPS tensor / driver MiB"],training),
    el("p","","FP32 MPS, one paired seed. Digit batches contain 64 images and video batches 32 clips. Wall time includes evaluation and checkpointing, plus the failed KTH W-Flow attempt. Process peak RSS and sampled Metal memory overlap."),more,
    el("h3","","Selected checkpoints · Apple M4 inference"),
    table(["Study","Method","Updates","1 sample ms","8 samples ms","Outputs/s at 8"],inference),
    el("p","","FP32 MPS, five warm-ups then 20 synchronized passes per batch. Medians exclude encoding and classification. Both methods use one forward pass. The live labs use CPU."),
    anchor("Training records",evidence("costs"),"evidence.json")," · ",anchor("Raw timings",evidence("timings"),"inference.json"));
}

function recordedGalleries(kind, caption) {
  const details=el("details","research-figure"), grid=el("div","media-grid");
  details.append(el("summary","",caption));
  for (const method of ["wflow","drifting"]) {
    const box=el("figure","media-panel"), img=el("img");
    img.alt=names[method]+" · "+caption;
    img.loading="lazy"; img.src=evidence(kind+"-"+method);
    box.append(methodLabel(method),img);
    grid.append(box);
  }
  details.append(grid);
  return details;
}

function recordedVisuals(section, data) {
  if (!data) {
    section.append(el("p","notice","Verified M6 reports are unavailable. Check the local results snapshot."));
    return;
  }
  const {images,videos,evaluator,costs}=data;
  const test=videos.filter(m=>m.split==="test");
  const val=videos.filter(m=>m.split==="validation");
  section.append(el("h3","","MNIST · official test"), imageTable(images.filter(m=>m.split==="test")),
    el("p","","The independent reader achieved 98.13% accuracy on real test digits. Feature Fréchet uses its 64-dimensional embedding. TV uses all predictions against the uniform prior. Rejection means confidence below 80%. The V2 parent had prior test exposure."),
    recordedGalleries("mnist","95k EMA · uncurated digit grids"),
    el("h3","","MNIST V2 · validation selection"),
    imageTable(images.filter(m=>m.split==="validation")),
    el("p","","The minimum paired mean FD at "+num(costs.mnist_v2.selected)+" updates selected both models from "+
       Object.keys(costs.mnist_v2.candidates).length+" checkpoints. Drifting had lower test FD, reversing the validation ordering. FD depends on sample count."),
    el("h3","","KTH V2 · "+num(costs.kth_v2.selected)+" EMA"),
    el("p","","Selection used "+Object.keys(costs.kth_v2.candidates).length+" shared checkpoints, minimizing the mean composite on 96 validation draws. Reports below use 240 draws per method with 40 real references per action."));
  if (test.length) {
    section.append(el("h3","","Official test · held-out subjects"),videoTable(test),
      el("p","","Drifting had lower test distances in this pair. W-Flow had fewer uncertain predictions. Both outputs are too bright and show more flicker than real test clips. The two reports reuse generated draws and differ in real references."));
    for (const m of test) section.append(anchor(names[m.method]+" test report",evidence("kth-test-"+m.method),m.method+"-report.json"),"  ");
  } else section.append(el("p","notice","Only KTH validation results are available."));
  section.append(el("h3","","Validation subjects"),videoTable(val),
    el("p","","The independent action CNN scored "+pct(evaluator.ordered.accuracy,2)+" on "+evaluator.ordered.n+
      " real validation clips, "+pct(evaluator.shuffled.accuracy,2)+" shuffled and "+pct(evaluator.repeated.accuracy,2)+
      " repeated. Low confidence is below 70%. The composite combines embedding distance, predicted TV, variance and static/flicker gaps."));
  const pair=test.length?test:val, ref=pair[0].frozen.metrics;
  const controls=[["Ordered real",ref.real],...pair.map(m=>[names[m.method],m.frozen.metrics.generated]),
    ["Repeated real",ref.repeated],["Shuffled real",ref.shuffled]];
  section.append(el("h3","","Motion and appearance · "+pair[0].split),
    table(["Clips","Brightness","Frame change","2nd difference","Static","Flicker"],controls.map(([name,r])=>
      [name,shown(r.mean[0]),shown(r.mean[2],5),shown(r.mean[3],5),pct(r.static_fraction,2),pct(r.flicker_fraction,2)])),
    el("p","","Frame changes and second differences are mean absolute values without padding. Motion is measurable, but blurred and distorted silhouettes make actions ambiguous. Human recognizability remains unverified."),
    recordedGalleries("kth","90k EMA · uncurated clip grids"));
}

function resultPanel(root, data, models, key) {
  const section=el("section","result-section");
  root.append(section);
  const methods=["wflow","drifting"];
  const intro=(title,copy)=>section.append(el("h2","",title),el("p","",copy));
  if (key==="imbalance") {
    intro("RQ1 · Recovering rare modes","Dimension 2, batch 64. Cells show mean ± sample SD across three independently trained seeds per method. Recovery 1.000 is the reference level. Over-recovery can reflect misallocated mass.");
    const rows=[];
    for (const m of [.25,.05,.01,.001]) for (const method of methods) {
      const condition={d:2,b:64,m,method};
      rows.push([pct(m,m<.01?1:0),methodLabel(method),...["recovery","gate_recovery","absolute_error","rejection"].map(x=>meanSD(data.summaries,condition,x))]);
    }
    section.append(table(["Target prior","Method","Raw recovery","Gate recovery","Raw mass error","Rejection fraction"],rows),
      el("p","","There is no consistent W-Flow advantage. At 1% W-Flow recovered more gated mass but overestimated raw mass more. At 0.1% every W-Flow minority assignment failed the gate across the three seeds. Gate recovery divides accepted minority mass per all draws by the identically gated real fraction."),
      ...figures(data,["01","02","06"]), downloadSources(data,["summary","runs","mode-summary"]));
  } else if (key==="dimension") {
    intro("RQ2 · Increasing ambient dimension","Combined minority mass 1%, batch 64. The first two informative coordinates stay fixed. A typical random projection can dilute missed informative structure as nuisance coordinates increase.");
    const rows=[];
    for (const d of [2,8,32,128]) {
      // Both methods share each real reference. Use one method when summarizing it.
      const references=data.nuisance.filter(r=>r.dimension==d && r.batch==="64" && r.target==="0.01"
        && r.method==="wflow" && r.source==="real").map(r=>Number(r.mean_sd));
      const real=references.length ? shown(references.reduce((a,b)=>a+b)/references.length) : "—";
      for (const method of methods) {
        const condition={d,b:64,m:.01,method};
        rows.push([d,methodLabel(method),...["recovery","gate_recovery","sw1","nuisance_sd","step_ms"].map(x=>meanSD(data.summaries,condition,x)),real]);
      }
    }
    section.append(table(["Dimension","Method","Raw recovery","Gate recovery","Full-space SW1","Generated nuisance SD","ms/update","Real nuisance SD"],rows),
      ...figures(data,["03"]),downloadSources(data,["summary","nuisance","runs"]));
    section.append(el("p","","At 128 dimensions the gated ordering reversed in favor of Drifting. Both methods lost substantial nuisance variance relative to the target SD of 0.35."));
  } else if (key==="compute") {
    intro("RQ3 · Compute and learning","Synthetic CPU runs. Equal time uses the last available checkpoint within a training-time budget. Equal updates use the frozen 9,000-update endpoint and its larger evaluation panel.");
    const controls=el("div","result-controls"), prior=select(), seed=select(), out=el("div");
    choices(prior,[["0.25","25%"],["0.01","1%"]]);
    choices(seed,data.seeds.map(s=>[s,String(s)]));
    controls.append(labeled("Minority prior",prior),labeled("Training seed",seed));
    function update() {
      const rows=data.budgets.filter(r=>r.dimension==="2" && r.batch==="64" && r.target===prior.value &&
        r.seed===seed.value && r.comparison!=="equal_observations");
      rows.sort((a,b)=>Number(a.budget)-Number(b.budget) || a.method.localeCompare(b.method));
      const timingRows=methods.map(method=>{
        const condition={d:2,b:64,m:Number(prior.value),method};
        return [methodLabel(method),meanSD(data.summaries,condition,"step_ms"),meanSD(data.summaries,condition,"forward_samples_s"),
                meanSD(data.summaries,condition,"wall_seconds")];
      });
      out.replaceChildren(table(["Budget","Method","Checkpoint","Active s","Eval. draws","Full-space SW1"],rows.map(r=>[
        r.comparison==="equal_updates"?"9,000 updates":shown(r.budget,0)+" s",
        methodLabel(r.method),r.step?num(r.step):"Unavailable",shown(r.training_seconds,3),r.n?num(r.n):"—",shown(r.sw1)
      ])),el("h3","","Recorded training and inference cost"),
      table(["Method","ms / training update","Forward samples / s","Run wall s"],timingRows),
      el("p","","Timing rows summarize three CPU seeds. They are separate from live latency. Current visual throughput is shown in its own hardware context."));
    }
    prior.addEventListener("change",update); seed.addEventListener("change",update); update();
    section.append(controls,out,...figures(data,["04"]));
    visualCompute(section,data.visual);
    if (data.convergence.length) section.append(el("h3","","Finite Sinkhorn sensitivity"),
      el("p","","Worst flagged probe from each of eight production runs. Doubling iterations reduced maximum row error from 0.0434 to 0.00417. Median time for two maps rose from 3.52 to 6.88 ms. Training used 80 iterations."),
      table(["Run","Checkpoint","Iterations","Cross row L1","Self row L1","Two maps (ms)"],data.convergence.map(r=>[
        r.id.slice(0,8),num(r.step),r.iterations,shown(r.cross_row,7),shown(r.self_row,7),shown(1000*Number(r.two_maps_seconds),2)
      ])));
    section.append(downloadSources(data,["budgets","budget-summary","production-probe","fixed-probe","transport","runs"]));
  } else if (key==="batch") {
    intro("RQ5 · Batch size and visibility","If the combined minority prior is m, then (1 − m)ᴮ is the probability a batch of size B contains neither designated minority mode. This calculation applies to real sampling.");
    const rows=[];
    for (const m of [.25,.01]) for (const b of [32,64]) for (const method of methods) {
      const condition={d:2,b,m,method};
      const empirical=data.batches.find(r=>Number(r.target)===m && Number(r.batch)===b && r.method===method);
      rows.push([pct(m,0),b,methodLabel(method),meanSD(data.summaries,condition,"missing_both"),
        pct(empirical?.expected_missing_both,2),meanSD(data.summaries,condition,"gate_recovery")]);
    }
    section.append(table(["Prior","Batch","Method","Observed absent fraction ± SD","Theoretical absent","Gate recovery ± SD"],rows));
    section.append(el("h3","","Paired change in gate recovery · B32 minus B64"),
      table(["Prior","Method","Seed pairs","Mean change","Sample SD"],data.interaction.map(r=>[
        pct(r.target,0),methodLabel(r.method),r.seeds,shown(r.mean),shown(r.sd)
      ])));
    const equal=data.budgets.filter(r=>r.comparison==="equal_observations" && r.seed===String(data.seeds[0]));
    section.append(el("p","","Halving batch size at the 1% prior increased the observed absence rate from 52.37% to 71.97%. These selected contrasts show no clear additional penalty specific to W-Flow."));
    section.append(el("h3","","Equal-observation endpoints · first recorded seed"),
      table(["Prior","Batch","Method","Real observations","Updates","Evaluation draws","Gate recovery"],equal.map(r=>[
        pct(r.target,0),r.batch,methodLabel(r.method),num(r.real_observations),num(r.step),num(r.n),shown(r.gate_recovery)
      ])),...figures(data,["05"]),downloadSources(data,["interaction","interaction-summary","budgets","runs"]));
  } else {
    intro("RQ4 · Image and video generation","Visual comparisons use a single training seed per paired condition. Independent readers measure feature similarity and predicted-class coverage. A confident prediction can still accompany an implausible sample.");
    recordedVisuals(section,data.visual);
    const pilot=models.filter(m=>m.lab==="video" && m.phase==="pilot");
    if (pilot.length) {
      const pilots=el("details");
      pilots.append(el("summary","","Development pilots · validation only"),videoTable(pilot));
      section.append(pilots);
    }
  }
  const details=el("details");
  details.append(el("summary","","Study limitations"),el("p","",
    "The synthetic target is a specific eight-mode ring. Finite Sinkhorn solves, representation choices and compact architecture adaptations affect these comparisons. Visual scores reflect one paired seed and imperfect evaluators. Generator inference uses one neural evaluation. The diffusion comparison was deferred."));
  section.append(details);
}
function setupResearch(root, models) {
  const nav=el("div","research-nav"), body=el("div");
  root.replaceChildren(nav,body);
  const areas={imbalance:"Imbalance",dimension:"Dimensionality",compute:"Compute",batch:"Batch size",visual:"Visual generation"};
  let data;
  async function show(key) {
    nav.querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.key===key)));
    body.replaceChildren(el("div","empty","Reading frozen evidence…"));
    try {
      data ??= await json(endpoint+"/results");
      if (nav.querySelector('[aria-pressed="true"]')?.dataset.key!==key) return;
      body.replaceChildren(); resultPanel(body,data,models,key);
    } catch (err) {body.replaceChildren(el("p","notice",err.message));}
  }
  for (const [key,label] of Object.entries(areas)) {
    const button=action(label,true);
    button.dataset.key=key; button.addEventListener("click",()=>show(key)); nav.append(button);
  }
  show("imbalance");
}

async function initialize(site) {
  const routes=["overview","synthetic","image","video","results"];
  let models, researchLoaded=false;
  function route() {
    const hash=location.hash.slice(1);
    const current=routes.includes(hash)?hash:"overview";
    for (const name of routes) site.querySelector("#"+name).hidden=name!==current;
    site.querySelectorAll("section.page[hidden] video").forEach(v=>v.pause());
    site.querySelectorAll("nav a").forEach(a=>a.getAttribute("href")==="#"+current?
      a.setAttribute("aria-current","page"):a.removeAttribute("aria-current"));
    if (current==="results" && models && !researchLoaded) {
      researchLoaded=true; setupResearch(site.querySelector("#research-content"),models);
    }
  }
  window.addEventListener("hashchange",()=>{route();if(location.hash!=="#main-content")window.scrollTo(0,0);});
  route();
  try {
    const data=await json(endpoint+"/catalog");
    models=data.models;
    plotReference(site.querySelector("#reference-plot"),data.reference);
    const imageVariants=new Set(models.filter(m=>m.lab==="image").map(m=>m.step)).size;
    const videos=models.filter(m=>m.lab==="video"), production=videos.filter(m=>m.phase==="production");
    const available=[
      [num(data.runs)+" synthetic runs",num(data.pairs)+" matched pairs · "+data.seeds.length+" training seeds per condition"],
      [imageVariants+" MNIST checkpoints per method",imageVariants?"Verified production checkpoints":"No verified checkpoints imported"],
      [production.length?"KTH production available":videos.length?"KTH pilot only":"KTH unavailable",
       production.length?(production.some(m=>m.split==="test")?"Official test report available":"Validation evidence"):"Production checkpoints pending"]
    ];
    for (const [title,sub] of available) {
      const div=el("div"); div.append(el("strong","",title),el("small","",sub)); site.querySelector("#availability").append(div);
    }
    for (const lab of ["synthetic","image","video"]) setupLab(site.querySelector('[data-lab="'+lab+'"]'),lab,models);
    const final=models.filter(m=>m.lab==="image" && m.preferred);
    const v2=final.length===2?final:models.filter(m=>m.variant==="mnist-v2");
    if (v2.length===2) {
      const w=mnistReport(v2.find(m=>m.method==="wflow")), d=mnistReport(v2.find(m=>m.method==="drifting"));
      const note=site.querySelector("#overview-finding");
      note.textContent="The "+num(v2[0].step)+"-update MNIST V2 pair reached test reader-feature Fréchet distances of "+shown(w.feature_frechet,3)+
        " for W-Flow and "+shown(d.feature_frechet,3)+" for Drifting. This comparison uses one training seed.";
      note.hidden=false;
    }
    route();
  } catch(err) {
    const error=site.querySelector("#app-error"); error.textContent=err.message; error.hidden=false;
  }
}
function mount() {
  const site=document.getElementById("wflow-site");
  if (!site || site.dataset.ready) return false;
  site.dataset.ready="true";
  initialize(site);
  return true;
}
if (!mount()) {
  const observer=new MutationObserver(()=>{if(mount()) observer.disconnect();});
  observer.observe(document.documentElement,{childList:true,subtree:true});
}

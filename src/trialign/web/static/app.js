"use strict";
const $ = id => document.getElementById(id);
const labels = {equivalent:"Equivalent",a_more_restrictive:"A more restrictive",b_more_restrictive:"B more restrictive",partial_overlap:"Partial overlap",contradictory_or_disjoint:"Contradictory / disjoint",related_not_comparable:"Related, not comparable",unrelated:"Unrelated",ambiguous:"Ambiguous"};
const agreementLabel = pair => pair.comparison_mode==="continuous_similarity" ? (pair.agreement_score?.accepted ? `Agreement ${pair.agreement_score.agreement.toFixed(3)} / 1` : "Agreement needs review") : labels[pair.label]||"Not resolved";
const coverageLabels = {supported_candidate:"Supported candidate",needs_review:"Needs review",not_examined:"Not examined (run limit)",no_candidate_found:"No counterpart assigned"};
let current = null, selected = null, detailKey = "", polling = null, health = null, uploaded = null, pendingFiles = {combined:[], A:[], B:[]}, catalogTrials = [], viewEpoch = 0;
const running = run => ["queued","running","cancelling"].includes(run.status);
function node(tag, text, cls) { const e=document.createElement(tag); if(text!==undefined)e.textContent=text; if(cls)e.className=cls; return e; }
function notice(text,error=false){$("notice").hidden=!text;$("notice").textContent=text;$("notice").className="notice"+(error?" error":"");}
async function api(path,body){const response=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw Error(result.error||"Request failed");return result;}
let selectableTrials = [];
let startingComparison = false;
function trialLabel(t) { return `${t.trial_id.startsWith("uploaded-") ? t.title : t.trial_id + " · " + t.title} (${t.criteria} criteria)`; }
function updateSelectionSummary() {
  const root = $("selectionSummary");
  root.replaceChildren();
  root.hidden=!$("trialA").value&&!$("trialB").value;
  for (const side of ["A", "B"]) {
    const trial = selectableTrials.find(t => t.trial_id === $("trial" + side).value);
    root.append(node("p", `Trial ${side}: ${trial ? trialLabel(trial) : "Choose a matching trial"}`));
  }
  const valid = $("trialA").value && $("trialB").value && $("trialA").value !== $("trialB").value;
  $("compareButton").disabled = !valid || startingComparison || !!(current && running(current));
}
function renderTrialOptions(side, selectedId, {editing = false} = {}) {
  const input = $("trialSearch" + side), list = $("trialOptions" + side);
  if (!editing) input.value = selectedId || "";
  const query = input.value.trim().toLowerCase();
  const matches = selectableTrials.filter(t => `${t.trial_id} ${t.title}`.toLowerCase().includes(query));
  list.replaceChildren();
  for (const t of matches) {
    const option = node("option"); option.value = t.trial_id; option.label = trialLabel(t); list.append(option);
  }
  const exact = query ? selectableTrials.filter(t => t.trial_id.toLowerCase() === query || t.title.toLowerCase() === query) : [];
  const trial = exact.length === 1 ? exact[0] : null;
  $("trial" + side).value = trial?.trial_id || "";
  if (trial) input.value = trial.trial_id;
  input.setAttribute("aria-invalid", String(!!query&&!trial));
  $("trialSearchStatus" + side).textContent = !query ? "" : trial ? trialLabel(trial)
    : matches.length ? `${matches.length} matches · choose a trial from the suggestions`
    : "No matching trial. Enter an NCT number or choose a suggestion.";
  updateSelectionSummary();
}
function resetTrialSearches() {
  for (const side of ["A", "B"]) renderTrialOptions(side, $("trial" + side).value);
}
function trialOptions(trials) {
  selectableTrials = trials;
  for (const side of ["A", "B"]) renderTrialOptions(side, "");
}
for (const side of ["A", "B"]) {
  for (const event of ["input", "change"]) $("trialSearch" + side).addEventListener(event,
    () => renderTrialOptions(side, "", {editing:true}));
}

function savedRunLabel(run){
  const date=new Intl.DateTimeFormat("en-US",{year:"2-digit",month:"2-digit",day:"2-digit",hour:"numeric",minute:"2-digit",second:"2-digit",timeZone:"America/New_York"}).format(new Date(run.created_at));
  const status=typeof run.display_status==="string"&&run.display_status.trim()?run.display_status.trim():run.status;
  const note=typeof run.note==="string"?run.note.trim():"";
  const shortNote=note.length>64?note.slice(0,64)+"…":note;
  return `${date} · ${run.trial_label_a||run.trial_a} ↔ ${run.trial_label_b||run.trial_b} · ${status}${shortNote?" · "+shortNote:""}`;
}
async function loadSaved(){
  const {runs}=await api("/api/runs"),select=$("savedRuns"),previous=current?.run_id||select.value;
  select.replaceChildren(node("option","Choose a saved comparison"));select.firstChild.value="";
  for(const run of runs){
    const option=node("option",savedRunLabel(run));option.value=run.run_id;
    option.title=[run.file_name,run.note].filter(Boolean).join(" · ");select.append(option);
  }
  select.value=previous||"";
}
function setActive(run){if(current?.run_id!==run.run_id){reviewPanelOpen=false;closePointPreview();$("contributionFilter").value="all";$("contributionSearch").value="";resetTrialSearches();$("trialA").value=run.trial_a;$("trialB").value=run.trial_b;resetTrialSearches();$("savedRuns").value=run.run_id;}current=run;render();if(polling)clearTimeout(polling);if(running(run))polling=setTimeout(poll,950);}
async function poll(){
  if(!current)return;
  const id=current.run_id,epoch=viewEpoch;
  try{
    const result=await api("/api/runs/"+id);
    if(epoch!==viewEpoch||current?.run_id!==id)return;
    setActive(result);
    if(!running(result))await loadSaved();
  }catch(error){
    if(epoch!==viewEpoch||current?.run_id!==id)return;
    notice(error.message,true);polling=setTimeout(poll,2500);
  }
}
function render(){const run=current;$("emptyState").hidden=true;$("workspace").hidden=false;$("compareButton").disabled=running(run);$("importButton").disabled=running(run);$("cancelButton").hidden=false;$("cancelButton").disabled=!running(run)||run.status==="cancelling";$("cancelButton").textContent=run.status==="cancelling"?"Stopping…":"Stop comparison";for(const id of ["trialA","trialB","trialSearchA","trialSearchB","swap","useCatalog","prepareUpload","uploadMode","chooseCombined","chooseA","chooseB","savedRuns"]){$(id).disabled=running(run);}$("exportButton").hidden=false;$("exportButton").href=`/api/runs/${run.run_id}/export`;$("runStatus").textContent=run.status.replaceAll("_"," ");$("timeUsage").textContent=`Time budget: ${run.max_seconds/60} min`;$("runMessage").textContent=(run.comparison_mode==="continuous_similarity"?"":"Historical relationship run. Start a new comparison for direct agreement and two-layer importance scoring. ")+run.message;$("callUsage").textContent=run.max_model_calls==null?`${run.model_calls} LLM calls · no call cap`:`${run.model_calls}/${run.max_model_calls} LLM calls`;$("progress").max=Math.max(1,run.summary.candidate_pairs);$("progress").value=run.summary.compared_pairs;$("statPairs").textContent=`${run.summary.compared_pairs} / ${run.summary.candidate_pairs}`;$("statSupported").textContent=run.summary.supported_pairs;$("statReview").textContent=run.summary.needs_review;$("statSaved").textContent=run.summary.reviewed_items??run.summary.reviewed_pairs;
updateSelectionSummary();updateInputSummary(run);if(!selected||!run.results.some(p=>p.pair_id===selected))selected=run.results[0]?.pair_id||null;renderRows();renderDetail();renderCoverage();renderActivity();renderRunMetadata();renderTrialScore();}
function byId(id){return [...current.criteria_a,...current.criteria_b].find(r=>r.criterion_id===id);}
function renderRows(){const list=$("pairRows");list.replaceChildren();const filter=$("resultFilter").value,search=$("searchResults").value.toLowerCase();for(const pair of current.results){if(filter==="review"&&!pair.should_escalate||filter==="supported"&&pair.should_escalate||filter==="reviewed"&&!current.reviews[pair.pair_id])continue;const a=byId(pair.criterion_a_id),b=byId(pair.criterion_b_id);if(search&&!`${a.entity} ${a.source} ${b.entity} ${b.source}`.toLowerCase().includes(search))continue;const row=node("button",undefined,"pair-row"+(selected===pair.pair_id?" active":""));row.append(node("strong",a.entity==="unspecified"&&b.entity==="unspecified"?"Criterion comparison":`${a.entity} ↔ ${b.entity}`));row.append(node("span",a.source.slice(0,100)+(a.source.length>100?"…":""),"snippet"));row.append(node("span",agreementLabel(pair),"tag"+(pair.should_escalate?" review":"")));if(current.reviews[pair.pair_id])row.append(node("span","Reviewed","tag saved"));row.addEventListener("click",()=>{selected=pair.pair_id;renderRows();renderDetail();});list.append(row);}if(!list.children.length)list.append(node("p",running(current)?"Waiting for the first comparison…":"No comparisons match this filter."));}
function sourceCard(row,side){const card=node("section",undefined,"source-card");card.append(node("div",`TRIAL ${side} · ${row.original_trial_id||row.upload_sheet||row.upload_file||row.trial_id}`,"eyebrow"));card.append(node("div",row.source,"source-text"));card.append(node("div",`${row.role_unspecified?"role unspecified":row.criterion_type} · ${row.entity}${row.unit?" · "+row.unit:""} · source review: ${row.review_status||"not recorded"}`,"source-meta"));const details=node("details");details.append(node("summary","Source, parent and context"));details.append(node("p",row.parent_statement,"parent-text"));if(row.governing_context)details.append(node("p",row.governing_context,"parent-text"));if(row.retrieved_context){const excerpt=node("details");excerpt.append(node("summary","Retrieved source excerpt"),node("p",row.retrieved_context,"parent-text"));details.append(excerpt);}for(const issue of row.source_quality_issues||[])details.append(node("p",issue,"tag review"));details.append(node("p",`${row.upload_file?row.upload_file+" / "+(row.upload_sheet||"table")+" / row "+row.upload_row+" · ":""}${row.original_criterion_id||row.criterion_id} · ${row.source_version||"imported source"}`,"source-meta"));if(row.source_uri){try{const url=new URL(row.source_uri);if(["https:","http:"].includes(url.protocol)){const a=node("a","Open registry source");a.href=url.href;a.target="_blank";a.rel="noopener noreferrer";details.append(a);}}catch{}}card.append(details);return card;}
function renderDetail(){const pair=current.results.find(r=>r.pair_id===selected);if(!pair){detailKey="";$("pairDetail").replaceChildren(node("div","Pair results will appear here as the workflow runs.","detail-empty"));return;}const key=`${current.run_id}:${selected}:${current.revision}:${running(current)}`;if(key===detailKey)return;detailKey=key;const root=$("pairDetail");root.replaceChildren();const title=node("div",undefined,"detail-title");title.append(node("h2",agreementLabel(pair)),node("span",pair.should_escalate?"Needs review":"Evidence-supported proposal","tag"+(pair.should_escalate?" review":"")));root.append(title);const sources=node("div",undefined,"source-columns");sources.append(sourceCard(byId(pair.criterion_a_id),"A"),sourceCard(byId(pair.criterion_b_id),"B"));root.append(sources);const explanation=node("section",undefined,"explanation");explanation.append(node("h3",pair.comparison_mode==="continuous_similarity"?"Agreement explanation":"Historical relationship explanation"),node("p",pair.rationale),node("p","Comparison frame: "+pair.common_frame,"frame"));if(pair.assumptions.length)explanation.append(node("p","Assumptions: "+pair.assumptions.join(" "),"frame"));if(pair.model_prediction){const model=pair.model_prediction;explanation.append(node("p",`Learned model proposal: ${labels[model.proposed_label]||"abstained"}. Scores are uncalibrated and require source review.`,"frame"));}root.append(explanation);
const critique=node("section",undefined,"critique "+pair.critic.verdict);critique.append(node("strong",`${["exact_tools","exact_agreement"].includes(pair.route)?"Rule audit":"Critic"}: ${pair.critic.verdict}`),node("div",pair.critic.rationale));if(pair.critic.issues.length){const ul=node("ul");for(const issue of pair.critic.issues)ul.append(node("li",issue));critique.append(ul);}root.append(critique);
const evidence=node("details",undefined,"evidence-list");evidence.append(node("summary","Evidence cited"));for(const item of pair.evidence)evidence.append(node("blockquote",`[${item.side}] ${item.quote}`));root.append(evidence);if(pair.comparison_mode!=="continuous_similarity")root.append(reviewForm(pair));const trace=node("details",undefined,"trace");trace.append(node("summary",`How this comparison was made · ${pair.trace.length} executed steps`));trace.append(node("pre",JSON.stringify(pair.trace,null,2)));root.append(trace);}
function reviewForm(pair){const section=node("section",undefined,"review-form");section.append(node("h3","Record your review"));const history=current.reviews[pair.pair_id]||[],latest=history.at(-1);const form=node("form");const fields=node("div",undefined,"review-fields"),nameLabel=node("label","Reviewer"),name=node("input");name.name="reviewer";name.placeholder="Your name";name.required=true;name.value=latest?.reviewer_id||"";nameLabel.append(name);const labelLabel=node("label","Final relationship"),select=node("select");for(const [value,text]of Object.entries(labels)){const o=node("option",text);o.value=value;select.append(o);}select.value=latest?.final_label||pair.label||"ambiguous";labelLabel.append(select);fields.append(nameLabel,labelLabel);form.append(fields);const noteLabel=node("label","Rationale"),note=node("textarea");note.name="rationale";note.placeholder="Explain why you accept or change the proposed relationship.";note.required=true;note.value=latest?.rationale||"";noteLabel.append(note);form.append(noteLabel);const save=node("button","Save review","primary");save.type="submit";save.disabled=running(current);form.append(save);if(running(current))form.append(node("p","Review saving becomes available when the run finishes."));if(history.length)section.append(node("p",`${history.length} saved decision(s) · latest by ${latest.reviewer_id} on ${new Date(latest.created_at).toLocaleString()}`,"review-history"));form.addEventListener("submit",async event=>{event.preventDefault();save.disabled=true;try{const result=await api(`/api/runs/${current.run_id}/review`,{pair_id:pair.pair_id,reviewer_id:name.value,rationale:note.value,final_label:select.value,status:select.value==="ambiguous"?"ambiguous":select.value===pair.label?"accepted":"corrected",expected_revision:current.revision});notice("Review saved. Its previous versions remain in the exported history.");setActive(result);}catch(error){notice(error.message,true);save.disabled=false;}});section.append(form);return section;}
function renderCoverage(){for(const side of ["a","b"]){const root=$("coverage"+side.toUpperCase());root.replaceChildren();for(const row of current["criteria_"+side]){const details=node("details",undefined,"coverage-item"),summary=node("summary");summary.append(node("span",coverageLabels[row.alignment_status],"tag"+(row.alignment_status!=="supported_candidate"?" review":"")),document.createTextNode(row.entity));details.append(summary,node("p",row.source));if(row.alignment_reason)details.append(node("p",row.alignment_reason));root.append(details);}}}
function renderActivity(){const log=$("activityLog");log.replaceChildren();for(const event of current.events.slice(-12)){const li=node("li");li.append(node("time",new Date(event.time).toLocaleTimeString()),document.createTextNode(event.stage.replaceAll("."," → ")));if(event.data.tool)li.append(document.createTextNode(" · "+event.data.tool));if(event.data.label)li.append(document.createTextNode(" · "+(labels[event.data.label]||event.data.label)));if(event.data.verdict)li.append(document.createTextNode(" · "+event.data.verdict));log.append(li);}log.scrollTop=log.scrollHeight;}
$("compareButton").addEventListener("click",async()=>{if(startingComparison)return;startingComparison=true;notice("");$("compareButton").disabled=true;try{resetTrialSearches();if(!$("trialA").value||!$("trialB").value||$("trialA").value===$("trialB").value)throw Error("Choose two different trials from the suggestions before comparing.");const run=await api("/api/runs",{comparison_mode:"continuous_similarity",dataset_id:uploaded?.dataset_id||null,trial_a:$("trialA").value,trial_b:$("trialB").value,max_pairs:Number($("pairLimit").value),scoring_settings:configuredScoringSettings(),max_model_calls:configuredCallLimit(),max_seconds:configuredTimeLimit(),judge_model:$("settingsJudgeModel").value.trim(),critic_model:$("settingsCriticModel").value.trim(),retrieval_model:$("retrievalModel").value,encoder_options:configuredEncoderOptions(),use_relationship_model:$("useTrainedRelationship").checked,pricing:configuredPricing(),use_llm:$("useLlm").checked});selected=null;detailKey="";setActive(run);await loadSaved();}catch(error){notice(error.message,true);}finally{startingComparison=false;updateSelectionSummary();}});
$("cancelButton").addEventListener("click",async()=>{try{setActive(await api(`/api/runs/${current.run_id}/cancel`,{}));}catch(error){notice(error.message,true);}});
$("swap").addEventListener("click",()=>{resetTrialSearches();const a=$("trialA").value;$("trialA").value=$("trialB").value;$("trialB").value=a;resetTrialSearches();});
$("savedRuns").addEventListener("change",async event=>{if(!event.target.value)return;try{selected=null;detailKey="";await openRun(await api("/api/runs/"+event.target.value));}catch(error){notice(error.message,true);}});
$("resultFilter").addEventListener("change",()=>current&&renderRows());$("searchResults").addEventListener("input",()=>current&&renderRows());
function updateInputSummary(run=null){$("useCatalog").hidden=!uploaded;const root=$("inputSummary");root.replaceChildren();if(run){root.append(node("strong",run.input_origin||"Saved criterion catalog"),node("p",`Displayed run: ${run.trial_a} · ${run.title_a||""}: ${run.criteria_a.length} criteria ↔ ${run.trial_b} · ${run.title_b||""}: ${run.criteria_b.length} criteria`));return;}if(uploaded){root.append(node("strong","Comparison source: uploaded files only"),node("p",uploaded.files.join(", ")));for(const t of uploaded.trials){root.append(node("p",`${t.title}: ${t.criteria} criteria`));const preview=node("details");preview.append(node("summary","Preview uploaded source"));for(const text of t.preview||[])preview.append(node("p",text));root.append(preview);}if(uploaded.trials.length<2)root.append(node("p","Upload both trials together, or use the separate Trial A / Trial B upload fields."));}else {const count=catalogTrials.reduce((sum,t)=>sum+t.criteria,0);root.append(node("strong",`Saved corpus active · ${catalogTrials.length} trials · ${count.toLocaleString()} criteria`),node("p","Choose Trial A and Trial B below, then click Compare trials. Import criteria to use your own files instead."));}}
function clearRunView(){viewEpoch++;if(polling)clearTimeout(polling);current=null;selected=null;detailKey="";localStorage.removeItem("trialign-last-run");$("workspace").hidden=true;$("emptyState").hidden=false;$("exportButton").hidden=true;$("cancelButton").disabled=true;$("savedRuns").value="";for(const id of ["trialA","trialB","trialSearchA","trialSearchB","swap","useCatalog","importButton","prepareUpload","uploadMode","chooseCombined","chooseA","chooseB","savedRuns"]){$(id).disabled=false;}$("cancelButton").textContent="Stop comparison";}
function selectUploaded(data,{clear=true}={}){uploaded=data;if(clear)clearRunView();trialOptions(data.trials);if(data.trials.length>=2){$("trialA").value=data.trials[0].trial_id;$("trialB").value=data.trials[1].trial_id;}else{$("trialA").value=data.trials[0]?.trial_id||"";$("trialB").value="";}resetTrialSearches();updateInputSummary();}
async function openRun(run){
  const epoch=++viewEpoch;
  if(run.dataset_id){
    if(uploaded?.dataset_id!==run.dataset_id){
      const data=await api("/api/uploads/"+run.dataset_id);
      if(epoch!==viewEpoch)return;
      selectUploaded(data,{clear:false});
    }
  }else{
    const data=await api("/api/trials");
    if(epoch!==viewEpoch)return;
    catalogTrials=data.trials;uploaded=null;localStorage.removeItem("trialign-upload");trialOptions(catalogTrials);
  }
  setActive(run);
}
$("importButton").addEventListener("click",()=>{$("uploadPanel").hidden=!$("uploadPanel").hidden;});
$("uploadMode").addEventListener("change",()=>{const separate=$("uploadMode").value==="separate";$("combinedUpload").hidden=separate;$("separateUpload").hidden=!separate;});
for(const [button,input,side,label]of [["chooseCombined","fileInput","combined","combinedFiles"],["chooseA","fileInputA","A","filesA"],["chooseB","fileInputB","B","filesB"]]){$(button).addEventListener("click",()=>$(input).click());$(input).addEventListener("change",event=>{pendingFiles[side]=Array.from(event.target.files);$(label).textContent=pendingFiles[side].map(f=>f.name).join(", ")||"No files selected.";event.target.value="";});}
async function filePayload(file,side){if(file.size>15000000)throw Error("Upload limit is 15 MB total.");const content_base64=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(",")[1]);reader.onerror=reject;reader.readAsDataURL(file);});return {filename:file.name,content_base64,side};}
$("prepareUpload").addEventListener("click",async()=>{const button=$("prepareUpload");button.disabled=true;try{const separate=$("uploadMode").value==="separate";if(separate&&(!pendingFiles.A.length||!pendingFiles.B.length))throw Error("Choose files for both Trial A and Trial B.");const chosen=separate?[...pendingFiles.A.map(file=>({file,side:"A"})),...pendingFiles.B.map(file=>({file,side:"B"}))]:pendingFiles.combined.map(file=>({file,side:""}));if(!chosen.length)throw Error("Choose a workbook or criteria files first.");if(chosen.reduce((sum,x)=>sum+x.file.size,0)>15000000)throw Error("Upload limit is 15 MB total.");const files=await Promise.all(chosen.map(x=>filePayload(x.file,x.side)));const result=await api("/api/import",{files,text_column:$("textColumn").value.trim(),trial_column:$("trialColumn").value.trim(),role:$("uploadRole").value});selectUploaded(result);$("uploadPanel").hidden=true;notice(`Ready: ${result.record_count} uploaded criteria across ${result.trials.length} trials. ${result.trials.length===2?"Both trials selected automatically.":"Choose the trials to compare."} ${result.warnings.join(" ")}`);}catch(error){notice(error.message,true);}finally{button.disabled=false;}});
$("useCatalog").addEventListener("click",async()=>{
  if(current&&running(current)){notice("Stop the current comparison before switching inputs.",true);return;}
  const button=$("useCatalog"),epoch=++viewEpoch;
  button.disabled=true;button.textContent="Loading saved corpus…";
  try{
    const data=await api("/api/trials");
    if(epoch!==viewEpoch)return;
    if(!data.trials.length)throw Error("The saved corpus is unavailable in this installation. Your uploaded inputs are still selected.");
    clearRunView();catalogTrials=data.trials;uploaded=null;
    localStorage.removeItem("trialign-upload");
    pendingFiles={combined:[],A:[],B:[]};
    for(const id of ["combinedFiles","filesA","filesB"]){$(id).textContent="No files selected.";}
    $("uploadPanel").hidden=true;
    trialOptions(catalogTrials);updateSelectionSummary();
    updateInputSummary();notice(`Saved corpus loaded: ${catalogTrials.length} trials. Select two trials below to compare.`);
    $("trialSearchA").focus();
  }catch(error){notice(error.message,true);}
  finally{button.disabled=false;button.textContent="Use saved corpus instead";}
});
function configuredScoringSettings(){
  const input=$("unmatchedPenalty"),value=input.valueAsNumber;
  if(input.value.trim()===""||!Number.isFinite(value)||value<0||value>1)throw Error("Set an unmatched penalty between 0 and 1.");
  return {unmatched_penalty:value,importance:$("importanceMode").value};
}
function configuredCallLimit(){
  if($("unlimitedCalls").checked)return null;
  const value=$("callLimit").valueAsNumber;
  if(!Number.isInteger(value)||value<0)throw Error("Set a nonnegative whole-number call limit or choose Unlimited in Provider settings.");
  return value;
}
function configuredTimeLimit(){
  const minutes=$("timeBudgetMinutes").valueAsNumber;
  if(!Number.isInteger(minutes)||minutes<1||minutes>60)throw Error("Set a whole-number time budget from 1 to 60 minutes.");
  return minutes*60;
}
function configuredPricing(){
  const pricing={};
  for(const agent of ["judge","critic"]){
    pricing[agent]={};
    for(const [suffix,key] of [["Input","input_per_million"],["Cached","cached_input_per_million"],["Output","output_per_million"]]){
      const input=$(agent+"Price"+suffix),value=input.value===""?null:input.valueAsNumber;
      if(value!==null&&(!Number.isFinite(value)||value<0))throw Error("Prices must be nonnegative numbers or blank.");
      pricing[agent][key]=value;
    }
    const rates=pricing[agent];
    if(Object.values(rates).some(v=>v!==null)&&(rates.input_per_million===null||rates.output_per_million===null))throw Error("Provide both input and output prices for each priced model.");
  }
  return pricing;
}
function configuredEncoderOptions(){
  const integer=(id,min,max)=>{const value=Number($(id).value);if(!Number.isInteger(value)||value<min||value>max)throw Error("Encoder setting outside permitted range: "+$(id).parentElement.textContent.trim());return value;};
  const bm25=$("retrievalModel").value==="bm25",minScore=Number($("encoderMinScore").value);
  if(!Number.isFinite(minScore)||minScore<(bm25?0:-1)||(!bm25&&minScore>1))throw Error(bm25?"BM25 threshold must be nonnegative.":"Cosine threshold must be between -1 and 1.");
  const k1=Number($("bm25K1").value),b=Number($("bm25B").value);
  if(!Number.isFinite(k1)||k1<=0||k1>20||!Number.isFinite(b)||b<0||b>1)throw Error("Set BM25 k1 > 0 and ≤ 20, and b between 0 and 1.");
  return {bm25_k1:k1,bm25_b:b,device:$("encoderDevice").value,batch_size:integer("encoderBatchSize",1,256),max_seq_length:integer("encoderMaxLength",16,8192),min_score:minScore,ngram_max:integer("encoderNgram",1,3),max_features:$("encoderMaxFeatures").value.trim()?integer("encoderMaxFeatures",100,500000):null};
}
$("retrievalModel").addEventListener("change",()=>{
  const bm25=$("retrievalModel").value==="bm25",threshold=$("encoderMinScore");threshold.min=bm25?0:-1;
  if(bm25)threshold.removeAttribute("max");else threshold.max=1;
  if(Number(threshold.value)<Number(threshold.min)||(!bm25&&Number(threshold.value)>1))threshold.value=0;
  const model=health?.retrieval_models?.find(m=>m.id===$("retrievalModel").value);
  if(model?.max_seq_length){$("encoderMaxLength").value=model.max_seq_length;$("encoderMaxLength").max=model.max_seq_length;}
  else $("encoderMaxLength").max=8192;
});
function saveProviderSettings(){
  try{
    configuredCallLimit();configuredTimeLimit();configuredPricing();configuredEncoderOptions();configuredScoringSettings();
    for(const id of ["settingsJudgeModel","settingsCriticModel"]){
      if(!$(id).value.trim())throw Error("Provide both judge and critic model names.");
    }
    $("settingsValidation").hidden=true;
    return true;
  }catch(error){$("settingsValidation").textContent=error.message;$("settingsValidation").hidden=false;return false;}
}
function closeProviderSettings(){if(saveProviderSettings())$("providerSettings").close();}
function initializeCallSettings(){
  $("retrievalModel").value="tfidf";$("encoderDevice").value="cpu";$("encoderBatchSize").value=16;$("encoderMaxLength").value=384;$("encoderMinScore").value=0;$("encoderNgram").value=2;$("bm25K1").value=1.5;$("bm25B").value=.75;$("encoderMaxFeatures").value="";$("useTrainedRelationship").checked=false;
  $("timeBudgetMinutes").value=15;$("callLimit").value=200;$("unmatchedPenalty").value=1;$("importanceMode").value="llm_two_layer";
  $("unlimitedCalls").checked=false;$("callLimit").disabled=false;
  for(const agent of ["judge","critic"])for(const suffix of ["Input","Cached","Output"])$(agent+"Price"+suffix).value="";
}
function renderRunMetadata(){
  const root=$("runMetadata");root.replaceChildren();
  const settings=current.provider_settings,metrics=current.metrics,cost=current.cost_estimate;
  const add=(label,value)=>root.append(node("dt",label),node("dd",String(value??"Not recorded")));
  add("Run ID",current.run_id);add("Run file",current.file_name);
  add("Score contract",current.trial_score?.version);add("Scoring settings",JSON.stringify(current.trial_score?.settings||{}));
  add("Note",current.note||"None");
  if(current.display_status)add("Display status",current.display_status);
  add("Retrieval",settings?.retrieval_model||current.encoder);
  const encoder=current.encoder_metadata||settings?.encoder_metadata;
  if(encoder){add("Encoder revision",encoder.revision||"Not applicable");add("Encoder settings",JSON.stringify(encoder.options||{}));add("Encoder input format",encoder.serializer||"Not recorded");add("Embedding cache hit",encoder.cache_hit);add("Effective token limit",encoder.effective_max_seq_length);}
  if(settings?.relationship_artifact)add("Relationship artifact",settings.relationship_artifact.artifact_sha256);
  if(encoder?.testing_only||settings?.relationship_artifact?.testing_only)add("Model status","Draft pilot — testing only; labels not human validated");
  add("Configured judge model",settings?.judge_model||current.model);
  add("Configured critic model",settings?.critic_model||current.critic_model);
  add("Execution judge model",current.model||(settings?"Not used":"Not recorded"));
  add("Execution critic model",current.critic_model||(settings?"Not used":"Not recorded"));
  add("Resolved API models",current.resolved_models?.length?current.resolved_models.join(", "):"None reported");
  add("Contextual models enabled",settings?String(settings.use_llm):String(current.use_llm));
  add("Call budget",current.max_model_calls??"Unlimited");add("Time budget",`${current.max_seconds/60} minutes`);
  add("Pair limit",current.requested_pair_limit===0?"All assigned counterparts":current.requested_pair_limit);
  for(const [key,label] of [["elapsed_seconds","Total elapsed"],["retrieval_seconds","Retrieval"],["execution_seconds","Comparison execution"],["worker_thread_cpu_seconds","Local worker CPU"],["api_request_seconds","API request time"]]){
    add(label,metrics?.[key]===undefined?"Not recorded":`${metrics[key].toFixed(2)} seconds`);
  }
  add("Input / output tokens",`${current.usage?.input_tokens??0} / ${current.usage?.output_tokens??0}`);
  add("Estimated API cost",cost?.estimated_api_cost_usd==null?"Unavailable":`$${cost.estimated_api_cost_usd.toFixed(6)} USD`);
  if(cost?.estimated_api_cost_usd==null&&cost?.known_api_cost_usd!==undefined)add("Known API subtotal",`$${cost.known_api_cost_usd.toFixed(6)} USD (partial)`);
  if(cost?.reasons?.length)add("Cost unavailable because",cost.reasons.join(" "));
  if(settings?.pricing)for(const agent of ["judge","critic"]){
    const rates=settings.pricing.rates[agent];
    add(`${agent} input / cached / output $ per 1M`,[rates.input_per_million,rates.cached_input_per_million,rates.output_per_million].map(v=>v===null?"Unknown":v).join(" / "));
  }
  add("Cost scope",cost?.scope||"No cost metadata was recorded for this historical run.");
  add("Local compute",metrics?.local_device);add("Platform",metrics?`${metrics.platform} ${metrics.machine}; Python ${metrics.python_version}`:null);
  add("Created / finished",`${current.created_at} / ${current.finished_at||"In progress"}`);
}
$("unlimitedCalls").addEventListener("change",()=>{$("callLimit").disabled=$("unlimitedCalls").checked;});
initializeCallSettings();
$("providerSettingsButton").addEventListener("click",async()=>{
  try{
    health=await api("/api/health");

    $("settingsCredentialStatus").textContent=health.llm_configured?"Configured locally":"Not configured — tools-only comparison is available";
    $("providerSettings").showModal();
  }catch(error){notice("Could not load provider settings: "+error.message,true);}
});
$("closeProviderSettings").addEventListener("click",closeProviderSettings);
$("providerSettings").addEventListener("cancel",event=>{event.preventDefault();closeProviderSettings();});
let settingsBackdropDown=false;
function outsideSettings(event){
  const rect=$("providerSettings").getBoundingClientRect();
  return event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom;
}
$("providerSettings").addEventListener("pointerdown",event=>{settingsBackdropDown=event.target===$("providerSettings")&&outsideSettings(event);});
$("providerSettings").addEventListener("click",event=>{
  if(settingsBackdropDown&&event.target===$("providerSettings")&&outsideSettings(event))closeProviderSettings();
  settingsBackdropDown=false;
});

function resetComparisonForm(){
  current=null;selected=null;detailKey="";uploaded=null;pendingFiles={combined:[],A:[],B:[]};
  if(polling)clearTimeout(polling);
  for(const key of ["trialign-last-run","trialign-upload","trialign-reviewer"])localStorage.removeItem(key);
  for(const input of document.querySelectorAll("main input:not([type=checkbox])"))input.value="";
  $("uploadMode").value="combined";$("uploadRole").value="";$("resultFilter").value="all";
  $("savedRuns").value="";$("uploadPanel").hidden=true;$("workspace").hidden=true;
  $("emptyState").hidden=false;$("exportButton").hidden=true;$("compareButton").disabled=true;
}
async function init(){
  resetComparisonForm();
  try{
    health=await api("/api/health");
    if(["agent-runtime-1","agent-runtime-2","agent-runtime-3","agent-runtime-4","agent-runtime-5","agent-runtime-6","agent-runtime-7","agent-runtime-8","agent-runtime-9","agent-runtime-10","agent-runtime-11"].includes(health.version)){
      notice("The Python server is running an older version. Stop it with Control + C, restart python scripts/trialign.py serve --open-browser, then refresh this page.",true);return;
    }
    $("providerState").textContent=health.llm_configured?`· ${health.model}`:"· not configured; tools-only mode available";
    $("useLlm").checked=health.llm_configured;
    for(const model of health.retrieval_models||[]){const option=[...$("retrievalModel").options].find(o=>o.value===model.id);if(option){option.disabled=!model.available;option.title=model.reason||"";option.textContent=model.label;}if(model.id==="trained")$("useTrainedRelationship").disabled=!model.available;}
    const pilot=health.retrieval_models?.find(m=>m.id==="trained"&&m.available&&m.testing_only);$("pilotModelNotice").hidden=!pilot;
    $("settingsJudgeModel").value=health.model||"gpt-4o-mini";
    $("settingsCriticModel").value=health.critic_model||health.model||"gpt-4o-mini";
    $("capabilities").textContent=`Skills: ${health.skills.map(s=>s.title).join("; ")}. Tools: ${health.tools.join(", ")}. Hooks: ${health.hooks.join(", ")}.`;
    catalogTrials=(await api("/api/trials")).trials;
    trialOptions(catalogTrials);await loadSaved();updateInputSummary();
  }catch(error){notice(error.message+". Check that the local server is running.",true);}
}
init();

let selectedScoreUnit = null, selectedCriterionId = null, mapBusy = false, reviewPanelOpen = false;
let pointPreviewTimer = null, pointPreviewAnchor = null;
let mapView={runId:null,x:0,y:0,zoom:1,svg:null,apply:null,matchedBounds:null},mapDragging=false,mapIgnoreClickUntil=0;
function unitSide(unit){return unit.side|| (unit.kind==="matched"?"BOTH":current.criteria_a.some(r=>r.criterion_id===unit.criterion_ids[0])?"A":"B");}
function trialCaption(side,full=false){return `Trial ${side} · ${current["trial_"+side.toLowerCase()]}${full?" — "+(current["title_"+side.toLowerCase()]||""):""}`;}
function severityKnown(item){return item?.importance!=null&&item.method!=="equal_baseline";}
function severityText(item){return severityKnown(item)?item.importance.toFixed(3):"Not assessed";}
function severityOrigin(item){return item?.method==="human_importance"?"Human reviewed":item?.method==="llm_two_layer"&&item.importance!=null?"LLM proposed":item?.method==="equal_baseline"?"Equal baseline weight 1":"Fallback weight 1; needs assessment";}
function unitSeverity(unit){return (unit.importance_values||[]).map(item=>`${item.side||unitSide(unit)}: ${severityText(item)}`).join(" · ");}
function selectScoreUnit(unit,id=null,scroll=true){
  reviewPanelOpen=true;closePointPreview();
  selectedScoreUnit=unit.unit_id;selectedCriterionId=id||unit.criterion_ids[0];
  renderImpactRows();renderCriterionMap();renderUnmatchedRows();renderScoreDetail();
  if(scroll)$("scoreDetail").scrollIntoView({behavior:"smooth",block:"start"});
}
function renderTrialScore(){
  const score=current.trial_score;if(!score)return;
  $("trialScoreValue").textContent=score.estimate==null?"Not available":`${score.estimate.toFixed(1)} / 100`;
  $("trialScoreRange").textContent=score.estimate==null?score.message:`${score.status==="reviewed"?"Human-reviewed calculation":"Provisional estimate"} · unresolved-score range ${score.lower.toFixed(1)}–${score.upper.toFixed(1)}. A higher score means more similar eligibility requirements.`;
  $("trialScoreMessage").textContent=score.message;
  $("scoreMode").textContent=score.settings?.importance==="equal"?"Equal-weight baseline · severity not assessed":"Severity-weighted trial comparison";
  const missing=score.unassessed_importance||0;
  $("scoreDataWarning").hidden=missing===0&&score.settings?.importance!=="equal";
  $("scoreDataWarning").textContent=score.settings?.importance==="equal"?"This is an equal-weight baseline, not a severity assessment. Start a two-layer LLM or manual-importance comparison to assess severity.":`${missing} criterion severity values have not been assessed. Their score effects currently use fallback weights, not LLM severity estimates. You can review them below; new LLM runs attempt that assessment when a provider is configured.`;
  const failures=Object.entries(current.importance_assessments||{}).filter(([,assessment])=>assessment.error).map(([side,assessment])=>`Trial ${side.toUpperCase()}: ${assessment.message||"Severity assessment failed."}`);
  if(failures.length){$("scoreDataWarning").hidden=false;$("scoreDataWarning").textContent+=" "+failures.join(" ");}
  const legend=$("trialLegend");legend.replaceChildren();
  for(const side of ["A","B"]){const entry=node("div",undefined,"trial-key trial-"+side.toLowerCase());entry.append(node("span",side,"trial-badge"),node("span",trialCaption(side,true)));legend.append(entry);}
  const units=score.contributions;
  if(!units.some(u=>u.unit_id===selectedScoreUnit)){
    const ordered=[...units].sort((a,b)=>(b.kind==="unmatched")-(a.kind==="unmatched")||b.weight-a.weight);
    selectedScoreUnit=ordered[0]?.unit_id||null;selectedCriterionId=ordered[0]?.criterion_ids[0]||null;
  }
  renderImpactRows();renderCriterionMap();renderUnmatchedRows();renderScoreDetail();
}
function renderImpactRows(){
  const score=current.trial_score,root=$("scoreRows");root.replaceChildren();
  const filter=$("contributionFilter").value||"all",query=$("contributionSearch").value.trim().toLowerCase();
  const units=score.contributions.filter(unit=>{
    const side=unitSide(unit);
    return (filter==="all"||filter==="matched"&&unit.kind==="matched"||filter==="unmatched-a"&&unit.kind==="unmatched"&&side==="A"||filter==="unmatched-b"&&unit.kind==="unmatched"&&side==="B"||filter==="unassessed"&&unit.importance_values.some(item=>!severityKnown(item)))&&(!query||`${unit.title} ${unit.sources.join(" ")}`.toLowerCase().includes(query));
  }).sort((a,b)=>Math.abs(b.contribution)-Math.abs(a.contribution)||a.unit_id.localeCompare(b.unit_id));
  const scale=Math.max(1,...score.contributions.map(u=>Math.abs(u.contribution)));
  $("impactScale").textContent=`−${scale.toFixed(1)} ← 0 → +${scale.toFixed(1)}`;
  for(const unit of units){
    const side=unitSide(unit),uncertain=unit.uncertain||unit.importance_values.some(item=>!severityKnown(item));
    const row=node("button",undefined,`impact-row trial-${side.toLowerCase()}${selectedScoreUnit===unit.unit_id?" selected":""}${uncertain?" uncertain":""}`);row.type="button";
    row.setAttribute("aria-pressed",String(selectedScoreUnit===unit.unit_id));
    const label=node("span",undefined,"impact-label");label.append(node("strong",unit.title),node("span",unit.kind==="matched"?"Matched · A ↔ B":`${trialCaption(side)} · unmatched`,"impact-provenance"),node("span",`Severity ${unitSeverity(unit)}`,"impact-severity"));
    const track=node("span",undefined,"impact-track"),bar=node("span",undefined,"impact-bar");
    const width=50*Math.abs(unit.contribution)/scale;bar.style.width=`${width}%`;bar.style.left=`${unit.contribution<0?50-width:50}%`;track.append(bar);
    row.append(label,track,node("span",`${unit.contribution>=0?"+":""}${unit.contribution.toFixed(2)}`,"impact-value"));
    row.title=`${unit.sources.join(" ↔ ")} · ${uncertain?"Provisional or missing assessment":"Assessed proposal"}`;
    row.addEventListener("click",()=>selectScoreUnit(unit));root.append(row);
  }
  if(!units.length)root.append(node("p","No contributions match this filter."));
  const total=score.contributions.reduce((sum,u)=>sum+u.contribution,0);
  $("scoreReconciliation").textContent=score.estimate==null?"":`50.00 reference ${total<0?"−":"+"} ${Math.abs(total).toFixed(2)} = ${score.estimate.toFixed(2)}. Bars show signed score points, not severity itself. All bars share the same scale; dashed outlines indicate uncertainty.`;
}
function renderUnmatchedRows(){
  const units=current.trial_score.contributions.filter(u=>u.kind==="unmatched").sort((a,b)=>unitSide(a).localeCompare(unitSide(b))||b.weight-a.weight||a.unit_id.localeCompare(b.unit_id));
  const a=units.filter(u=>unitSide(u)==="A").length,b=units.length-a;
  $("unmatchedSummary").textContent=`Trial A: ${a} unmatched · Trial B: ${b} unmatched. “Unmatched” means no counterpart was assigned; check the source before concluding the rule is absent.`;
  const root=$("unmatchedRows");root.replaceChildren();
  for(const unit of units){
    const side=unitSide(unit),item=unit.importance_values[0],row=node("tr",undefined,`trial-${side.toLowerCase()}${selectedScoreUnit===unit.unit_id?" selected":""}`);
    const trial=node("td");trial.append(node("span",trialCaption(side),"trial-pill"));
    const criterion=node("td"),button=node("button",undefined,"criterion-link");button.type="button";button.append(node("strong",unit.title),node("span",unit.sources[0],"criterion-excerpt"));button.addEventListener("click",()=>selectScoreUnit(unit));criterion.append(button);
    const severity=node("td");severity.append(node("strong",severityText(item),"severity-number"),node("span",severityOrigin(item),"cell-note"));
    const effect=node("td");effect.append(node("strong",`${unit.contribution>=0?"+":""}${unit.contribution.toFixed(2)} points`),node("span",!severityKnown(item)?"Uses baseline/fallback weight":unit.uncertain?"Absence not yet verified":"Reviewed comparison","cell-note"));
    row.append(trial,criterion,severity,effect);root.append(row);
  }
  if(!units.length){const row=node("tr"),cell=node("td","Every criterion has an assigned counterpart. Matched differences can still lower similarity.");cell.colSpan=4;row.append(cell);root.append(row);}
}
function svgNode(tag,attrs={},text){const element=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [key,value]of Object.entries(attrs))element.setAttribute(key,String(value));if(text!==undefined)element.textContent=text;return element;}
function renderCriterionMap(){
  closePointPreview();
  const root=$("criterionMap"),projection=current.criterion_map;root.replaceChildren();
  $("buildMapButton").hidden=!!projection?.points?.length||running(current);$("buildMapButton").disabled=mapBusy;
  for(const id of ["mapZoomIn","mapZoomOut","mapReset","mapFocusMatches","mapHighlightMatches"])$(id).disabled=!projection?.points?.length;
  if(!projection?.points?.length){mapView.svg=null;mapView.apply=null;root.append(node("p",running(current)?"Preparing the criterion map from the selected retrieval model…":"This saved run has no criterion map yet. Build it from its saved criteria without rerunning LLM comparisons.","map-empty"));$("mapDescription").textContent="";return;}
  if(mapView.runId!==current.run_id){mapView={runId:current.run_id,x:0,y:0,zoom:1,svg:null,apply:null,matchedBounds:null};$("mapHighlightMatches").checked=false;}
  const points=projection.points,unitLookup=new Map();for(const u of current.trial_score.contributions)for(const id of u.criterion_ids)unitLookup.set(id,u);
  const model=current.encoder||current.provider_settings?.retrieval_model||"recorded model";
  $("mapDescription").textContent=`${{tfidf:"TF–IDF lexical vectors",bm25:"BM25-weighted lexical features (not BM25 score distances)",biobert:"BioBERT mean-pooled embeddings",mpnet:"MPNet embeddings",biolord:"BioLORD embeddings",trained:"Registered trained embeddings"}[model]||model} · shared 2-D projection. Nearby points suggest similar representations, not proven clinical agreement. Overlapping matched points are spaced slightly on screen so each can be selected; saved coordinates stay unchanged. Lines indicate assigned matches only.`;
  const svg=svgNode("svg",{viewBox:"0 0 640 380",tabindex:0,role:"group","aria-label":"Criterion point cloud: Trial A blue, Trial B orange. Lines connect matched criteria. Hover or focus a point to preview its criterion."});
  const xmin=Math.min(...points.map(p=>p.x)),xmax=Math.max(...points.map(p=>p.x)),ymin=Math.min(...points.map(p=>p.y)),ymax=Math.max(...points.map(p=>p.y));
  const scale=Math.min(560/Math.max(xmax-xmin,1e-9),280/Math.max(ymax-ymin,1e-9));
  const coords=p=>[320+(p.x-(xmin+xmax)/2)*scale,175-(p.y-(ymin+ymax)/2)*scale];
  svg.append(svgNode("path",{d:"M 25 20 V 335 H 615",fill:"none",stroke:"#d4dce1"}));
  const active=current.trial_score.contributions.find(u=>u.unit_id===selectedScoreUnit);
  const groups=new Map(),positions=new Map();
  for(const point of points){const position=coords(point),key=position.map(v=>v.toFixed(4)).join(":");if(!groups.has(key))groups.set(key,[]);groups.get(key).push({point,position});}
  for(const group of groups.values()){
    group.sort((a,b)=>a.point.side.localeCompare(b.point.side)||a.point.criterion_id.localeCompare(b.point.criterion_id));
    const cols=Math.ceil(Math.sqrt(group.length)),rows=Math.ceil(group.length/cols),step=Math.min(16,560/cols,280/rows);
    group.forEach(({point,position},index)=>{
      const mx=(cols-1)*step/2,my=(rows-1)*step/2;
      const x=Math.max(20+mx,Math.min(620-mx,position[0])),y=Math.max(20+my,Math.min(325-my,position[1]));
      positions.set(point.criterion_id,[x+(index%cols-(cols-1)/2)*step,y+(Math.floor(index/cols)-(rows-1)/2)*step]);
    });
  }
  const compactMatches=[];
  for(const unit of current.trial_score.contributions.filter(u=>u.kind==="matched")){
    const [a,b]=unit.criterion_ids.map(id=>positions.get(id));
    if(a&&b&&Math.hypot(a[0]-b[0],a[1]-b[1])<22){
      const center=[(a[0]+b[0])/2,(a[1]+b[1])/2];
      let group=compactMatches.find(g=>Math.hypot(g.center[0]-center[0],g.center[1]-center[1])<28);
      if(!group){group={center,units:[]};compactMatches.push(group);}group.units.push(unit);
    }
  }
  for(const group of compactMatches)group.units.forEach((unit,i)=>{
    const cy=Math.max(30,Math.min(310,group.center[1]))+(i-(group.units.length-1)/2)*20;
    unit.criterion_ids.forEach((id,index)=>positions.set(id,[Math.max(35,Math.min(605,group.center[0]))+(index===0?-10:10),cy]));
  });
  const matchedPoints=current.trial_score.contributions.filter(u=>u.kind==="matched").flatMap(u=>u.criterion_ids.map(id=>positions.get(id))).filter(Boolean);
  mapView.matchedBounds=matchedPoints.length?{xmin:Math.min(...matchedPoints.map(p=>p[0])),xmax:Math.max(...matchedPoints.map(p=>p[0])),ymin:Math.min(...matchedPoints.map(p=>p[1])),ymax:Math.max(...matchedPoints.map(p=>p[1]))}:null;
  $("mapFocusMatches").disabled=!matchedPoints.length;$("mapFocusMatches").textContent=`Focus matches (${matchedPoints.length/2})`;
  for(const unit of current.trial_score.contributions.filter(u=>u.kind==="matched")){
    const pair=unit.criterion_ids.map(id=>positions.get(id));
    if(pair.length===2&&pair.every(Boolean)){
      const [a,b]=pair,selected=unit.unit_id===selectedScoreUnit;
      svg.append(svgNode("line",{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:selected?"#5c367b":"#8b6fa2","stroke-width":selected?2.5:1.8,"vector-effect":"non-scaling-stroke",class:"map-match-line","data-unit-id":unit.unit_id}));
    }
  }
  const drawPoints=[...points].sort((a,b)=>(unitLookup.get(a.criterion_id)?.kind==="matched")-(unitLookup.get(b.criterion_id)?.kind==="matched"));
  for(const point of drawPoints){
    const unit=unitLookup.get(point.criterion_id),row=byId(point.criterion_id);if(!row||!unit)continue;
    const [x,y]=positions.get(point.criterion_id),color=point.side==="A"?"#2475b0":"#c77624",selected=active?.criterion_ids.includes(point.criterion_id),item=unit.importance_values.find(i=>i.criterion_id===point.criterion_id);
    const label=`${trialCaption(point.side)} · ${row.entity} · ${unit.kind} · Severity ${severityText(item)}. ${row.source}`;
    const circle=svgNode("circle",{cx:x,cy:y,r:selected?7:unit.kind==="matched"?6:5,"data-base-r":selected?7:unit.kind==="matched"?6:5,"data-kind":unit.kind,fill:color,stroke:unit.kind==="matched"?"white":color,"stroke-width":selected?3:2,"vector-effect":"non-scaling-stroke",tabindex:0,role:"button","aria-label":label,"aria-pressed":String(!!selected),"aria-haspopup":"dialog","aria-controls":"criterionPointPopover","aria-expanded":"false",class:"criterion-point"});
    circle.addEventListener("mouseenter",event=>showPointPreview(point,unit,circle,event));
    circle.addEventListener("mouseleave",schedulePointPreviewClose);
    circle.addEventListener("focus",event=>showPointPreview(point,unit,circle,event));
    circle.addEventListener("blur",event=>{if(!$("criterionPointPopover")?.contains(event.relatedTarget))schedulePointPreviewClose();});
    circle.addEventListener("click",event=>showPointPreview(point,unit,circle,event));
    circle.addEventListener("keydown",event=>{if(["Enter"," "].includes(event.key)){event.preventDefault();showPointPreview(point,unit,circle,event);$("criterionPointReview").focus();}if(event.key==="Escape")closePointPreview();});svg.append(circle);
  }
  root.append(svg);mapView.svg=svg;
  mapView.apply=()=>{
    svg.setAttribute("viewBox",`${mapView.x} ${mapView.y} ${640/mapView.zoom} ${380/mapView.zoom}`);
    for(const circle of svg.querySelectorAll(".criterion-point")){
      circle.setAttribute("r",Number(circle.getAttribute("data-base-r"))/mapView.zoom);
      circle.setAttribute("opacity",($("mapHighlightMatches").checked&&circle.getAttribute("data-kind")!=="matched")?0.22:1);
    }
    $("mapZoomLevel").textContent=`${Math.round(mapView.zoom*100)}%`;
  };
  installMapNavigation(svg);mapView.apply();
  const preview=node("section",undefined,"point-popover");preview.id="criterionPointPopover";preview.hidden=true;preview.setAttribute("role","dialog");preview.setAttribute("aria-label","Criterion preview");
  preview.addEventListener("mouseenter",()=>clearTimeout(pointPreviewTimer));preview.addEventListener("mouseleave",schedulePointPreviewClose);
  preview.addEventListener("focusin",()=>clearTimeout(pointPreviewTimer));preview.addEventListener("focusout",event=>{if(!preview.contains(event.relatedTarget))schedulePointPreviewClose();});
  preview.addEventListener("keydown",event=>{if(event.key==="Escape"){const anchor=pointPreviewAnchor;closePointPreview();anchor?.focus();closePointPreview();}});root.append(preview);
}
function mapPosition(svg,event){
  if(svg.createSVGPoint&&svg.getScreenCTM?.()){
    const point=svg.createSVGPoint();point.x=event.clientX;point.y=event.clientY;
    return point.matrixTransform(svg.getScreenCTM().inverse());
  }
  const rect=svg.getBoundingClientRect();return {x:mapView.x+(event.clientX-rect.left)/rect.width*640/mapView.zoom,y:mapView.y+(event.clientY-rect.top)/rect.height*380/mapView.zoom};
}
function changeMapZoom(factor,event=null){
  if(!mapView.svg)return;closePointPreview();
  const old=mapView.zoom,anchor=event?mapPosition(mapView.svg,event):{x:mapView.x+320/old,y:mapView.y+190/old};
  const fx=(anchor.x-mapView.x)*old/640,fy=(anchor.y-mapView.y)*old/380;
  mapView.zoom=Math.max(.5,Math.min(20,old*factor));mapView.x=anchor.x-fx*640/mapView.zoom;mapView.y=anchor.y-fy*380/mapView.zoom;mapView.apply?.();
}
function resetMapView(){closePointPreview();mapView.x=0;mapView.y=0;mapView.zoom=1;mapView.apply?.();}
function focusMapMatches(){
  const b=mapView.matchedBounds;if(!b)return;closePointPreview();
  mapView.zoom=Math.max(.5,Math.min(12,500/Math.max(b.xmax-b.xmin,1),260/Math.max(b.ymax-b.ymin,1)));
  mapView.x=(b.xmin+b.xmax)/2-320/mapView.zoom;mapView.y=(b.ymin+b.ymax)/2-190/mapView.zoom;mapView.apply?.();
}
function installMapNavigation(svg){
  const pointers=new Map();let drag=null,pinch=null;
  const begin=()=>{
    const values=[...pointers.values()];
    if(values.length===1){drag={point:values[0],x:mapView.x,y:mapView.y,zoom:mapView.zoom};pinch=null;}
    if(values.length>=2){const [a,b]=values,mid={clientX:(a.clientX+b.clientX)/2,clientY:(a.clientY+b.clientY)/2};pinch={distance:Math.max(1,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)),zoom:mapView.zoom,anchor:mapPosition(svg,mid)};drag=null;mapDragging=true;closePointPreview();}
  };
  svg.addEventListener("wheel",event=>{event.preventDefault();changeMapZoom(Math.exp(-event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?300:1)*.006),event);},{passive:false});
  svg.addEventListener("pointerdown",event=>{if(event.pointerType==="mouse"&&event.button!==0)return;pointers.set(event.pointerId,{clientX:event.clientX,clientY:event.clientY});begin();});
  svg.addEventListener("pointermove",event=>{
    if(!pointers.has(event.pointerId))return;pointers.set(event.pointerId,{clientX:event.clientX,clientY:event.clientY});
    if(pointers.size>=2&&pinch){
      event.preventDefault();closePointPreview();const [a,b]=[...pointers.values()],mid={clientX:(a.clientX+b.clientX)/2,clientY:(a.clientY+b.clientY)/2},world=mapPosition(svg,mid);
      const fx=(world.x-mapView.x)*mapView.zoom/640,fy=(world.y-mapView.y)*mapView.zoom/380;
      mapView.zoom=Math.max(.5,Math.min(20,pinch.zoom*Math.pow(Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)/pinch.distance,1.6)));mapView.x=pinch.anchor.x-fx*640/mapView.zoom;mapView.y=pinch.anchor.y-fy*380/mapView.zoom;mapView.apply?.();return;
    }
    if(!drag)return;const dx=event.clientX-drag.point.clientX,dy=event.clientY-drag.point.clientY;
    if(!mapDragging&&Math.hypot(dx,dy)<4)return;mapDragging=true;closePointPreview();svg.setPointerCapture?.(event.pointerId);svg.classList.add("panning");event.preventDefault();
    const rect=svg.getBoundingClientRect(),worldPerPixel=Math.max(640/drag.zoom/rect.width,380/drag.zoom/rect.height);mapView.x=drag.x-dx*worldPerPixel;mapView.y=drag.y-dy*worldPerPixel;mapView.apply?.();
  });
  const finish=event=>{if(mapDragging)mapIgnoreClickUntil=Date.now()+300;pointers.delete(event.pointerId);if(svg.hasPointerCapture?.(event.pointerId))svg.releasePointerCapture(event.pointerId);svg.classList.remove("panning");mapDragging=false;if(pointers.size)begin();else{drag=null;pinch=null;}};
  svg.addEventListener("pointerup",finish);svg.addEventListener("pointercancel",finish);
  svg.addEventListener("keydown",event=>{
    if(["+","=","-","_","0","ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(event.key)){
      event.preventDefault();if(["+","="].includes(event.key))changeMapZoom(1.7);else if(["-","_"].includes(event.key))changeMapZoom(1/1.7);else if(event.key==="0")resetMapView();else{closePointPreview();const d=35/mapView.zoom;if(event.key==="ArrowLeft")mapView.x-=d;if(event.key==="ArrowRight")mapView.x+=d;if(event.key==="ArrowUp")mapView.y-=d;if(event.key==="ArrowDown")mapView.y+=d;mapView.apply?.();}
    }
  });
}
$("mapZoomIn").addEventListener("click",()=>changeMapZoom(1.7));$("mapZoomOut").addEventListener("click",()=>changeMapZoom(1/1.7));$("mapReset").addEventListener("click",resetMapView);$("mapFocusMatches").addEventListener("click",focusMapMatches);$("mapHighlightMatches").addEventListener("change",()=>mapView.apply?.());
function closePointPreview(){
  clearTimeout(pointPreviewTimer);pointPreviewTimer=null;
  const preview=$("criterionPointPopover");if(preview)preview.hidden=true;
  if(pointPreviewAnchor)pointPreviewAnchor.setAttribute("aria-expanded","false");pointPreviewAnchor=null;
}
function schedulePointPreviewClose(){
  clearTimeout(pointPreviewTimer);pointPreviewTimer=setTimeout(()=>{
    const preview=$("criterionPointPopover");if(preview?.contains(document.activeElement))return;
    closePointPreview();
  },220);
}
function showPointPreview(point,unit,anchor,event){
  if(mapDragging||Date.now()<mapIgnoreClickUntil)return;
  clearTimeout(pointPreviewTimer);const preview=$("criterionPointPopover"),row=byId(point.criterion_id);if(!preview||!row)return;
  if(pointPreviewAnchor&&pointPreviewAnchor!==anchor)pointPreviewAnchor.setAttribute("aria-expanded","false");pointPreviewAnchor=anchor;anchor.setAttribute("aria-expanded","true");
  preview.replaceChildren();preview.className="point-popover trial-"+point.side.toLowerCase();
  preview.append(node("div",trialCaption(point.side,true),"eyebrow"),node("h3",row.entity),node("p",row.source,"point-preview-text"));
  const severity=unit.importance_values.find(item=>item.criterion_id===point.criterion_id);
  preview.append(node("p",`${unit.kind==="matched"?"Matched criterion":"Unmatched criterion"} · Severity ${severityText(severity)}`,"point-preview-summary"));
  const button=node("button","Review / edit criterion","primary");button.id="criterionPointReview";button.type="button";button.addEventListener("click",()=>selectScoreUnit(unit,point.criterion_id));preview.append(button);
  preview.hidden=false;const rect=anchor.getBoundingClientRect(),size=preview.getBoundingClientRect();
  const x=Number.isFinite(event?.clientX)&&event.clientX!==0?event.clientX:rect.right,y=Number.isFinite(event?.clientY)&&event.clientY!==0?event.clientY:rect.top;
  preview.style.left=`${Math.max(12,Math.min(x+12,window.innerWidth-size.width-12))}px`;
  preview.style.top=`${Math.max(12,Math.min(y+12,window.innerHeight-size.height-12))}px`;
  clearTimeout(pointPreviewTimer);
}
$("contributionFilter").addEventListener("change",()=>current&&renderImpactRows());
$("contributionSearch").addEventListener("input",()=>current&&renderImpactRows());
$("buildMapButton").addEventListener("click",async()=>{
  if(!current||mapBusy)return;const id=current.run_id;mapBusy=true;$("buildMapButton").disabled=true;$("buildMapButton").textContent="Building map…";
  try{const result=await api(`/api/runs/${id}/criterion-map`,{});if(current?.run_id===id)setActive(result);}catch(error){notice(error.message,true);}finally{mapBusy=false;$("buildMapButton").disabled=false;$("buildMapButton").textContent="Build criterion map from saved inputs";}
});

function renderScoreDetail(){
  const root=$("scoreDetail"),unit=current.trial_score.contributions.find(u=>u.unit_id===selectedScoreUnit);
  root.hidden=!reviewPanelOpen;
  if(!reviewPanelOpen)return;
  root.replaceChildren();if(!unit){root.append(node("p","No score contributions available."));return;}
  root.append(node("p",unit.kind==="unmatched"?`${trialCaption(unitSide(unit),true)} · Unmatched criterion`:"Matched criteria · Trial A ↔ Trial B","eyebrow"),node("h2",unit.title));
  if(selectedCriterionId&&unit.criterion_ids.includes(selectedCriterionId)){
    const selectedRow=byId(selectedCriterionId),side=current.criteria_a.some(r=>r.criterion_id===selectedCriterionId)?"A":"B";
    root.append(node("p",`Reviewing ${trialCaption(side)} · ${selectedRow.entity}`,"frame"));
  }
  const severity=node("div",undefined,"selected-severity");
  for(const item of unit.importance_values||[]){const entry=node("div",undefined,"trial-key trial-"+(item.side||unitSide(unit)).toLowerCase());entry.append(node("strong",`Trial ${item.side||unitSide(unit)} · Severity ${severityText(item)}`),node("span",severityOrigin(item)),node("p",item.rationale));severity.append(entry);}root.append(severity,node("p",unit.reason));
  const back=node("button","Back to point cloud and contribution chart","secondary");back.addEventListener("click",()=>$("mapHeading").scrollIntoView({behavior:"smooth"}));root.append(back);
  for(const id of unit.criterion_ids)root.append(sourceCard(byId(id),current.criteria_a.some(r=>r.criterion_id===id)?"A":"B"));
  root.append(node("p",`Contribution bounds ${unit.lower_contribution.toFixed(3)} to ${unit.upper_contribution.toFixed(3)} points.`));
  root.append(node("p",`Agreement estimate ${unit.estimated_agreement.toFixed(3)} · criterion count ${unit.mass} · importance weight ${unit.weight.toFixed(3)} · contribution ${unit.contribution.toFixed(3)} points${unit.uncertain?" (uncertain)":""}`));
  if(unit.pair_id){const button=node("button","Inspect comparison evidence","secondary");button.addEventListener("click",()=>{selected=unit.pair_id;detailKey="";renderRows();renderDetail();$("pairEvidence").open=true;$("pairDetail").scrollIntoView({behavior:"smooth"});});root.append(button);}
  const form=node("form",undefined,"score-review-form");form.append(node("h3","Review continuous agreement"),node("p",unit.kind==="unmatched"?"Check that no corresponding requirement was missed. 0 confirms a full unmatched difference; an intermediate value needs a source-based explanation. This reviews agreement, not importance.":"0 = incompatible requirements; 1 = equivalent. Use intermediate values only with a defensible clinical frame. Criterion importance is reviewed separately below."));
  const history=current.score_reviews?.[unit.unit_id]||[],latest=history.at(-1);
  if(unit.review_outdated)form.append(node("p","A later relationship review invalidated the previous numeric score. Review it again.","tag review"));
  const field=(text,input)=>{const label=node("label",text);label.append(input);form.append(label);};
  const value=node("input");value.type="number";value.min="0";value.max="1";value.step="any";value.required=true;value.value=unit.review_outdated?"":latest?.agreement??"";field("Agreement (0–1)",value);
  const reviewer=node("input");reviewer.required=true;reviewer.value=latest?.reviewer_id||"";field("Reviewer",reviewer);
  const reason=node("textarea");reason.required=true;reason.value=latest?.rationale||"";field("Reason and source evidence",reason);
  const save=node("button","Save score review","primary");save.type="submit";save.disabled=running(current);form.append(save);
  if(history.length)form.append(node("p",`${history.length} saved score review(s); prior versions retained in export.`));
  form.addEventListener("submit",async event=>{event.preventDefault();save.disabled=true;try{setActive(await api(`/api/runs/${current.run_id}/score-review`,{unit_id:unit.unit_id,agreement:Number(value.value),reviewer_id:reviewer.value,rationale:reason.value,expected_revision:current.revision}));notice("Continuous score review saved; trial score recalculated.");}catch(error){notice(error.message,true);save.disabled=false;}});
  root.append(form);
  if(current.trial_score.settings.importance!=="equal")for(const importance of unit.importance_values||[])root.append(importanceReviewForm(importance));
}

function importanceReviewForm(item){
  const section=node("section",undefined,"score-review-form");
  section.append(node("h3",`Review Trial ${item.side||""} severity · ${item.entity}`),node("p",`${item.importance==null?"Not assessed; displayed estimate uses fallback 1":`Importance ${item.importance.toFixed(3)}`} · ${item.method.replaceAll("_"," ")}${item.rank?` · rank ${item.rank}`:""}`),node("p",item.rationale));
  if(item.quote)section.append(node("blockquote",item.quote));
  const form=node("form");
  const field=(title,input)=>{const label=node("label",title);label.append(input);form.append(label);};
  const value=node("input");value.type="number";value.min="0";value.max="1";value.step="any";value.required=true;value.value=item.importance??"";field("Importance / severity (0–1)",value);
  const reviewer=node("input");reviewer.required=true;field("Reviewer",reviewer);
  const rationale=node("textarea");rationale.required=true;field("Why this criterion matters in its trial context",rationale);
  const save=node("button","Save importance review","primary");save.type="submit";save.disabled=running(current);form.append(save);
  form.addEventListener("submit",async event=>{event.preventDefault();save.disabled=true;try{setActive(await api(`/api/runs/${current.run_id}/importance-review`,{criterion_id:item.criterion_id,importance:Number(value.value),reviewer_id:reviewer.value,rationale:rationale.value,expected_revision:current.revision}));notice("Importance saved; weighted contributions recalculated.");}catch(error){notice(error.message,true);save.disabled=false;}});
  section.append(form);return section;
}

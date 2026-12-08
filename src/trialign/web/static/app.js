"use strict";
const $ = id => document.getElementById(id);
const labels = {equivalent:"Equivalent",a_more_restrictive:"A more restrictive",b_more_restrictive:"B more restrictive",partial_overlap:"Partial overlap",contradictory_or_disjoint:"Contradictory / disjoint",related_not_comparable:"Related, not comparable",unrelated:"Unrelated",ambiguous:"Ambiguous"};
const agreementLabel = pair => pair.comparison_mode==="continuous_similarity" ? (pair.agreement_score?.accepted ? `Agreement ${pair.agreement_score.agreement.toFixed(3)} / 1` : "Agreement needs review") : labels[pair.label]||"Not resolved";
const coverageLabels = {supported_candidate:"Computer assessment available",needs_review:"Needs review",not_examined:"Not assessed before the run stopped",no_candidate_found:"No match identified"};
const statusText={queued:"Waiting to start",running:"In progress",cancelling:"Stopping",completed:"Completed",cancelled:"Stopped by user",limited:"Stopped at a limit",interrupted:"Interrupted",failed:"Stopped because of an error"};
const verdictText={accept:"Checks passed for the computer assessment",revise:"Assessment needs changes",escalate:"Needs reviewer assessment"};
function displayStatus(value){return statusText[value]||value.replaceAll("_"," ");}
function comparisonMessage(run){
  if(run.status==="failed")return "The comparison stopped because of an error. Completed work is saved; inspect Details & review for the recorded message.";
  if(run.status==="limited")return "A time or request limit was reached. Completed work is saved; unfinished comparisons still need assessment.";
  if(run.status==="cancelled")return "The comparison was stopped. Completed work is saved.";
  if(run.status==="interrupted")return "The server stopped before completion. Completed work is saved.";
  if(run.status==="completed")return "Calculation complete. Review criteria that still need source or agreement checks.";
  if(run.status==="queued")return "The comparison is waiting to start.";
  return activityLabel(run.events?.at(-1)?.stage||"");
}
function activityLabel(stage){
  if(/(cancel|stopping)/.test(stage))return "Saving completed work and stopping";
  if(/(budget|limit)/.test(stage))return "Checking the time and request limits";
  if(/importance.*(rank|ranking)/.test(stage))return "Ordering criteria by importance";
  if(/importance/.test(stage))return "Estimating criterion importance";
  if(/(retrieval|encode|assignment|candidate|matching)/.test(stage))return "Finding related criteria across the trials";
  if(/critic/.test(stage))return "Checking the agreement assessment against its evidence";
  if(/judge/.test(stage))return "Assessing how closely the requirements agree";
  if(/(tool|exact)/.test(stage))return "Applying a built-in comparison rule";
  if(/(source|evidence|validation|scope)/.test(stage))return "Checking source information and completeness";
  if(/(completed|finalize|finished)/.test(stage))return "Saving the comparison result";
  if(/(start|queued|created)/.test(stage))return "Starting the comparison";
  return "Comparison activity recorded";
}
function importanceExplanation(item){return item?.method?.startsWith("trained_importance_")?"Estimated by the local model from this criterion and its available trial context. This is a research importance value, not a probability of patient harm or exclusion. Check the source before accepting it.":item?.rationale||"Importance has not been assessed.";}
let current = null, selected = null, detailKey = "", polling = null, health = null, uploaded = null, pendingFiles = {combined:[], A:[], B:[]}, catalogTrials = [], viewEpoch = 0;
const running = run => ["queued","running","cancelling"].includes(run.status);
function node(tag, text, cls) { const e=document.createElement(tag); if(text!==undefined)e.textContent=text; if(cls)e.className=cls; return e; }
function notice(text,error=false){$("notice").hidden=!text;$("notice").textContent=text;$("notice").className="notice"+(error?" error":"");}
async function api(path,body){const response=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw Object.assign(Error(result.error||"Request failed"),{status:response.status});return result;}
// Three task-focused pages share one comparison and one run console.
let activePage="setup";
function explorationReady(){return !!current&&!running(current)&&!!current.trial_score?.contributions?.length;}
function showPage(page,{focus=false}={}){
  if(page!=="setup"&&!explorationReady())return;
  activePage=page;
  for(const name of ["setup","criteria","score"]){$(name+"Page").hidden=name!==page;const button=$("nav"+name);button.setAttribute("aria-current",name===page?"page":"false");}
  $("workspace").hidden=page==="setup"||!explorationReady();
  closePointPreview();closePathPreview();
  if(focus)window.scrollTo({top:0,behavior:"smooth"});
}
function updateWorkspaceNavigation(){
  const ready=explorationReady();
  for(const page of ["criteria","score"]){$("nav"+page).disabled=!ready;$("nav"+page).title=ready?"Open comparison results":"Available after the comparison finishes";}
  $("navRunState").textContent=current?(running(current)?"Comparison in progress":displayStatus(current.status)):"No comparison loaded";
  $("runProgress").hidden=!current;
  if(current){const n=current.summary?.candidate_pairs||0,done=current.summary?.compared_pairs||0;
    if(running(current)&&!n){$("progress").removeAttribute("value");$("progressLabel").textContent="Preparing criteria and estimating importance…";}
    else{$("progress").max=Math.max(1,n);$("progress").value=current.status==="completed"?Math.max(1,n):done;$("progressLabel").textContent=current.status==="completed"?"Comparison ready · explore criteria and contributions":`${done} of ${n} criterion pairs assessed · ${displayStatus(current.status)}`;}
  }
  if(!ready&&activePage!=="setup")activePage="setup";
  showPage(activePage);
}
function openRunConsole(){ $("runConsole").showModal(); }
function buildWorkspaceLayout(){
  const main=document.querySelector("main"),header=document.querySelector("header"),workspace=$("workspace"),panel=$("scoreHeading").closest(".score-panel");
  const setup=node("section",undefined,"workspace-page");setup.id="setupPage";setup.setAttribute("aria-label","Set up a comparison");main.prepend(setup);
  const criteria=node("section",undefined,"workspace-page");criteria.id="criteriaPage";
  const score=node("section",undefined,"workspace-page");score.id="scorePage";
  const nav=node("nav",undefined,"workspace-nav");nav.setAttribute("aria-label","Workspace pages");
  nav.innerHTML='<p class="eyebrow">Workspace</p><button id="navsetup" aria-current="page"><span>01</span> Set up comparison</button><button id="navcriteria" disabled><span>02</span> Criteria & differences</button><button id="navscore" disabled><span>03</span> Score contributions</button><p id="navRunState">No comparison loaded</p><button id="openRunConsole">Details & review <span aria-hidden="true">↗</span></button><p class="nav-help">Source text, review forms, settings and activity.</p>';
  header.after(nav);for(const name of ["setup","criteria","score"])$("nav"+name).addEventListener("click",()=>showPage(name,{focus:true}));
  const consoleWindow=node("dialog",undefined,"run-console");consoleWindow.id="runConsole";consoleWindow.setAttribute("aria-labelledby","runConsoleHeading");
  consoleWindow.innerHTML='<div class="console-heading"><div><p class="eyebrow">Details & review</p><h2 id="runConsoleHeading">Source evidence, saved reviews and comparison settings</h2></div><button id="closeRunConsole" class="secondary">Close</button></div><p>Read the source text, review individual criteria and inspect saved settings. Review edits update this saved comparison; they do not change the training dataset.</p><div id="consoleBody"></div>';
  document.body.append(consoleWindow);$("openRunConsole").addEventListener("click",openRunConsole);$("closeRunConsole").addEventListener("click",()=>consoleWindow.close());
  let backdrop=false;consoleWindow.addEventListener("pointerdown",e=>{const r=consoleWindow.getBoundingClientRect();backdrop=e.target===consoleWindow&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom);});consoleWindow.addEventListener("click",e=>{if(backdrop&&e.target===consoleWindow)consoleWindow.close();backdrop=false;});
  const consoleBody=$("consoleBody");consoleBody.append($("scoreDetail"));
  const provider=$("providerSettings"),inline=node("section",undefined,"setup provider-inline");inline.id="providerSettings";
  inline.innerHTML='<div class="settings-heading"><div><p class="eyebrow">Comparison methods</p><h2>Choose how to compare</h2></div><span id="providerSummary" class="tag">Importance and agreement are assessed separately</span></div><div class="provider-grid" id="primaryProviders"></div><p id="providerHint">Matching finds potentially related requirements. Agreement measures how closely those requirements align. Importance controls how much each criterion contributes to the total.</p>';
  for(const id of ["importanceMode","retrievalModel"]){inline.querySelector("#primaryProviders").append($(id).closest("label"));}
  for(const [id,label]of [["settingsJudgeModel","Agreement assessor (AI)"],["settingsCriticModel","Second check (AI)"]]){const wrapper=node("label",label);wrapper.append($(id));inline.querySelector("#primaryProviders").append(wrapper);}
  inline.append($("importancePilotNotice"));const credential=node("p","Online service key: ");credential.append($("settingsCredentialStatus"));inline.append(credential,$("settingsValidation"));
  const apply=$("closeProviderSettings");apply.textContent="Save settings";inline.append(apply);
  for(const section of [...provider.querySelectorAll(":scope > section")]){const advanced=node("details",undefined,"console-section");const heading=section.querySelector("h3");advanced.append(node("summary",heading?.textContent||"Provider details"));heading?.remove();advanced.append(section);consoleBody.append(advanced);}
  provider.replaceWith(inline);
  setup.append(main.querySelector(".heading"),inline,$("uploadPanel"),main.querySelector('section[aria-label="Comparison setup"]'),main.querySelector(".run-toolbar"));
  const progressCard=node("section",undefined,"setup run-progress");progressCard.id="runProgress";progressCard.hidden=true;progressCard.append($("runStatus").parentElement,$("progress"));const progressLabel=node("p",undefined,"progress-label");progressLabel.id="progressLabel";progressCard.append(progressLabel);setup.append(progressCard,$("emptyState"));document.body.append($("criterionPathPopover"));
  criteria.append($("mapHeading").closest(".dashboard-card"),$("criterionPathHeading").closest(".criterion-path-panel"));
  score.append($("weightingHeading").closest(".dashboard-card"),$("impactHeading").closest(".dashboard-card"),$("unmatchedHeading").closest(".unmatched-section"));
  for(const details of [...main.querySelectorAll("details"),...setup.querySelectorAll("details")]){if(!details.parentElement.closest("details"))consoleBody.append(details);}
  panel.querySelector(".dashboard-grid")?.remove();workspace.append(criteria,score);
  main.prepend($("notice"),setup);const actions=node("div",undefined,"header-actions");actions.append($("exportButton"));header.append(actions);
  $("criterionPathZoomIn").hidden=true;$("criterionPathZoomOut").hidden=true;$("criterionPathZoom").closest("label").hidden=true;
  const zoomLabel=node("span","100%","zoom-readout");zoomLabel.id="criterionPathZoomLevel";$("criterionPathReset").before(zoomLabel);
  $("criterionPathReset").textContent="Reset view";$("mapZoomIn").hidden=true;$("mapZoomOut").hidden=true;
  const help=node("p","Scroll/pinch to zoom; drag to move the view. Filled points have calculation inputs available. Hollow points need review. Neither style means clinical approval.","plot-help");$("criterionPath").before(help);
  const tableHelp=node("p","Overall importance share (%) = 50 × importance ÷ own-trial importance total. Score reduction (points) = importance share (%) × disagreement penalty. At the default full unmatched penalty, 1% share gives 1 point lost; at penalty 0.5 it gives 0.5 points. These are different quantities with equal numbers at the default.","metric-explainer");$("unmatchedHeading").after(tableHelp);
  const styleLegend=node("span",undefined,"dot-style-legend");styleLegend.innerHTML='<i class="filled-dot"></i> Filled: calculation inputs available <i class="hollow-dot"></i> Hollow: information needs review';document.querySelector(".path-legend").append(styleLegend);
  document.querySelector(".setup-bottom .checkbox").firstChild.textContent="";
  const llmText=$("useLlm").nextSibling;if(llmText?.nodeType===3)llmText.textContent=" Use online AI to assess agreement (and importance if selected) ";
  $("emptyState").querySelector("h2").textContent="Start with two trials";$("emptyState").querySelector("p").textContent="Choose the methods and two trials above. Results pages become available when the comparison finishes.";
  criteria.hidden=true;score.hidden=true;
}
buildWorkspaceLayout();
refineWorkspaceControls();
addScoreReadingGuide();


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
  const valid = $("trialA").value && $("trialB").value && $("trialA").value !== $("trialB").value && ($("inputSource").value!=="upload"||!!uploaded);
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
    : "No trial found. Enter an NCT identifier or choose a listed trial.";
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
function setActive(run){const changed=current?.run_id!==run.run_id,finished=!!current&&running(current)&&!running(run);if(current?.run_id!==run.run_id){selectedScoreUnit=null;selectedCriterionId=null;reviewPanelOpen=false;$("scoreDetail").hidden=true;closePointPreview();$("contributionFilter").value="all";$("contributionSearch").value="";resetTrialSearches();$("trialA").value=run.trial_a;$("trialB").value=run.trial_b;resetTrialSearches();$("savedRuns").value=run.run_id;}if(current?.run_id!==run.run_id||current&&running(current)&&!running(run))activePage=running(run)?"setup":"criteria";current=run;render();if(changed&&running(run))$("runProgress").scrollIntoView({behavior:"smooth",block:"center"});else if((changed||finished)&&!running(run))window.scrollTo({top:0,behavior:"smooth"});if(polling)clearTimeout(polling);if(running(run))polling=setTimeout(poll,950);}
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
function render(){const run=current;$("emptyState").hidden=true;$("workspace").hidden=false;$("compareButton").disabled=running(run);$("importButton").disabled=running(run);$("cancelButton").hidden=false;$("cancelButton").disabled=!running(run)||run.status==="cancelling";$("cancelButton").textContent=run.status==="cancelling"?"Stopping…":"Stop comparison";for(const id of ["trialA","trialB","trialSearchA","trialSearchB","inputSource","swap","useCatalog","prepareUpload","uploadMode","chooseCombined","chooseA","chooseB","savedRuns"]){$(id).disabled=running(run);}$("exportButton").hidden=false;$("exportButton").href=`/api/runs/${run.run_id}/export`;$("runStatus").textContent=displayStatus(run.status);$("timeUsage").textContent=`Maximum duration: ${run.max_seconds/60} min`;$("runMessage").textContent=comparisonMessage(run);$("callUsage").textContent=run.max_model_calls==null?`${run.model_calls} online AI assessment requests · no request limit`:`${run.model_calls}/${run.max_model_calls} online AI assessment requests`;$("progress").max=Math.max(1,run.summary.candidate_pairs);$("progress").value=run.summary.compared_pairs;$("statPairs").textContent=`${run.summary.compared_pairs} / ${run.summary.candidate_pairs}`;$("statSupported").textContent=run.summary.supported_pairs;$("statReview").textContent=run.summary.needs_review;$("statSaved").textContent=run.summary.reviewed_items??run.summary.reviewed_pairs;
updateSelectionSummary();updateInputSummary(run);if(!selected||!run.results.some(p=>p.pair_id===selected))selected=run.results[0]?.pair_id||null;renderRows();renderDetail();renderCoverage();renderActivity();renderRunMetadata();renderTrialScore();updateWorkspaceNavigation();}
function byId(id){return [...current.criteria_a,...current.criteria_b].find(r=>r.criterion_id===id);}
function renderRows(){const list=$("pairRows");list.replaceChildren();const filter=$("resultFilter").value,search=$("searchResults").value.toLowerCase();for(const pair of current.results){if(filter==="review"&&!pair.should_escalate||filter==="supported"&&pair.should_escalate||filter==="reviewed"&&!current.reviews[pair.pair_id])continue;const a=byId(pair.criterion_a_id),b=byId(pair.criterion_b_id);if(search&&!`${a.entity} ${a.source} ${b.entity} ${b.source}`.toLowerCase().includes(search))continue;const row=node("button",undefined,"pair-row"+(selected===pair.pair_id?" active":""));row.append(node("strong",a.entity==="unspecified"&&b.entity==="unspecified"?"Criterion comparison":`${a.entity} ↔ ${b.entity}`));row.append(node("span",a.source.slice(0,100)+(a.source.length>100?"…":""),"snippet"));row.append(node("span",agreementLabel(pair),"tag"+(pair.should_escalate?" review":"")));if(current.reviews[pair.pair_id])row.append(node("span","Reviewed","tag saved"));row.addEventListener("click",()=>{selected=pair.pair_id;renderRows();renderDetail();});list.append(row);}if(!list.children.length)list.append(node("p",running(current)?"Waiting for the first comparison…":"No comparisons match this filter."));}
function sourceCard(row,side){const card=node("section",undefined,"source-card");card.append(node("div",`TRIAL ${side} · ${row.original_trial_id||row.upload_sheet||row.upload_file||row.trial_id}`,"eyebrow"));card.append(node("div",row.source,"source-text"));card.append(node("div",`${row.role_unspecified?"Inclusion/exclusion not specified":({inclusion:"Inclusion requirement",exclusion:"Exclusion rule"}[row.criterion_type]||row.criterion_type)} · ${row.entity}${row.unit?" · "+row.unit:""} · source extraction: ${{accepted:"reviewed",corrected:"corrected",unreviewed:"not reviewed",pending:"review pending"}[row.review_status]||row.review_status||"review not recorded"}`,"source-meta"));const details=node("details");details.append(node("summary","Original paragraph and surrounding source text"));details.append(node("p",row.parent_statement,"parent-text"));if(row.governing_context)details.append(node("p",row.governing_context,"parent-text"));if(row.retrieved_context){const excerpt=node("details");excerpt.append(node("summary","Additional source text"),node("p",row.retrieved_context,"parent-text"));details.append(excerpt);}for(const issue of row.source_quality_issues||[])details.append(node("p",issue,"tag review"));details.append(node("p",`${row.upload_file?row.upload_file+" / "+(row.upload_sheet||"table")+" / row "+row.upload_row+" · ":""}${row.original_criterion_id||row.criterion_id} · ${row.source_version||"imported source"}`,"source-meta"));if(row.source_uri){try{const url=new URL(row.source_uri);if(["https:","http:"].includes(url.protocol)){const a=node("a","Open original source record");a.href=url.href;a.target="_blank";a.rel="noopener noreferrer";details.append(a);}}catch{}}card.append(details);return card;}
function renderDetail(){const pair=current.results.find(r=>r.pair_id===selected);if(!pair){detailKey="";$("pairDetail").replaceChildren(node("div","Pair results will appear here as the workflow runs.","detail-empty"));return;}const key=`${current.run_id}:${selected}:${current.revision}:${running(current)}`;if(key===detailKey)return;detailKey=key;const root=$("pairDetail");root.replaceChildren();const title=node("div",undefined,"detail-title");title.append(node("h2",agreementLabel(pair)),node("span",pair.should_escalate?"Needs review":"Computer assessment for review","tag"+(pair.should_escalate?" review":"")));root.append(title);if(pair.comparison_mode==="continuous_similarity")root.append(node("p","Agreement describes how closely the requirements align: 0 = no agreement, 1 = the same requirement. It is not a patient-eligibility probability.","method-reading-note"));const sources=node("div",undefined,"source-columns");sources.append(sourceCard(byId(pair.criterion_a_id),"A"),sourceCard(byId(pair.criterion_b_id),"B"));root.append(sources);const explanation=node("section",undefined,"explanation");explanation.append(node("h3",pair.comparison_mode==="continuous_similarity"?"Agreement explanation":"Explanation from an earlier comparison format"),node("p",pair.rationale),node("p","Basis for comparing these requirements: "+pair.common_frame,"frame"));if(pair.assumptions.length)explanation.append(node("p","Assumptions used: "+pair.assumptions.join(" "),"frame"));if(pair.model_prediction){const model=pair.model_prediction;explanation.append(node("p",`Earlier model suggestion: ${labels[model.proposed_label]||"abstained"}. These values have not been independently clinically validated; check the source.`,"frame"));}root.append(explanation);
const critique=node("section",undefined,"critique "+pair.critic.verdict);critique.append(node("strong",`${["exact_tools","exact_agreement"].includes(pair.route)?"Numerical rule check":"Second AI check"}: ${(verdictText[pair.critic.verdict]||pair.critic.verdict)}`),node("div",pair.critic.rationale));if(pair.critic.issues.length){const ul=node("ul");for(const issue of pair.critic.issues)ul.append(node("li",issue));critique.append(ul);}root.append(critique);
const evidence=node("details",undefined,"evidence-list");evidence.append(node("summary","Source passages supporting the assessment"));for(const item of pair.evidence)evidence.append(node("blockquote",`[${item.side}] ${item.quote}`));root.append(evidence);if(pair.comparison_mode!=="continuous_similarity")root.append(reviewForm(pair));const trace=node("details",undefined,"trace");trace.append(node("summary",`Technical audit: how this assessment was produced · ${pair.trace.length} recorded steps`));trace.append(node("pre",JSON.stringify(pair.trace,null,2)));root.append(trace);}
function reviewForm(pair){const section=node("section",undefined,"review-form");section.append(node("h3","Record your review"));const history=current.reviews[pair.pair_id]||[],latest=history.at(-1);const form=node("form");const fields=node("div",undefined,"review-fields"),nameLabel=node("label","Reviewer"),name=node("input");name.name="reviewer";name.placeholder="Your name";name.required=true;name.value=latest?.reviewer_id||"";nameLabel.append(name);const labelLabel=node("label","Your relationship assessment"),select=node("select");for(const [value,text]of Object.entries(labels)){const o=node("option",text);o.value=value;select.append(o);}select.value=latest?.final_label||pair.label||"ambiguous";labelLabel.append(select);fields.append(nameLabel,labelLabel);form.append(fields);const noteLabel=node("label","Reason for your decision"),note=node("textarea");note.name="rationale";note.placeholder="Explain why you accept or change the proposed relationship.";note.required=true;note.value=latest?.rationale||"";noteLabel.append(note);form.append(noteLabel);const save=node("button","Save review","primary");save.type="submit";save.disabled=running(current);form.append(save);if(running(current))form.append(node("p","Review saving becomes available when the run finishes."));if(history.length)section.append(node("p",`${history.length} saved decision(s) · latest by ${latest.reviewer_id} on ${new Date(latest.created_at).toLocaleString()}`,"review-history"));form.addEventListener("submit",async event=>{event.preventDefault();save.disabled=true;try{const result=await api(`/api/runs/${current.run_id}/review`,{pair_id:pair.pair_id,reviewer_id:name.value,rationale:note.value,final_label:select.value,status:select.value==="ambiguous"?"ambiguous":select.value===pair.label?"accepted":"corrected",expected_revision:current.revision});notice("Review saved. Its previous versions remain in the exported history.");setActive(result);}catch(error){notice(error.message,true);save.disabled=false;}});section.append(form);return section;}
function renderCoverage(){for(const side of ["a","b"]){const root=$("coverage"+side.toUpperCase());root.replaceChildren();for(const row of current["criteria_"+side]){const details=node("details",undefined,"coverage-item"),summary=node("summary");summary.append(node("span",coverageLabels[row.alignment_status],"tag"+(row.alignment_status!=="supported_candidate"?" review":"")),document.createTextNode(row.entity));details.append(summary,node("p",row.source));if(row.alignment_reason)details.append(node("p","Recorded matching explanation: "+row.alignment_reason));root.append(details);}}}
function renderActivity(){const log=$("activityLog");log.replaceChildren();for(const event of current.events){const li=node("li");li.title="Technical event: "+event.stage;li.append(node("time",new Date(event.time).toLocaleTimeString()),document.createTextNode(activityLabel(event.stage)));if(event.data.tool)li.append(document.createTextNode(" · numerical or source check"));if(event.data.label)li.append(document.createTextNode(" · "+(labels[event.data.label]||event.data.label)));if(event.data.verdict)li.append(document.createTextNode(" · "+(verdictText[event.data.verdict]||event.data.verdict)));if(event.data.message)li.append(node("span"," · "+event.data.message));log.append(li);}log.scrollTop=log.scrollHeight;}
$("compareButton").addEventListener("click",async()=>{if(startingComparison)return;if(!saveProviderSettings())return;if($("inputSource").value==="upload"&&!uploaded){notice("Prepare your uploaded criteria before comparing.",true);return;}showPage("setup");startingComparison=true;notice("");$("compareButton").disabled=true;try{resetTrialSearches();if(!$("trialA").value||!$("trialB").value||$("trialA").value===$("trialB").value)throw Error("Choose two different trials from the suggestions before comparing.");const run=await api("/api/runs",{comparison_mode:"continuous_similarity",dataset_id:uploaded?.dataset_id||null,trial_a:$("trialA").value,trial_b:$("trialB").value,max_pairs:Number($("pairLimit").value),scoring_settings:configuredScoringSettings(),max_model_calls:configuredCallLimit(),max_seconds:configuredTimeLimit(),judge_model:$("settingsJudgeModel").value.trim(),critic_model:$("settingsCriticModel").value.trim(),retrieval_model:$("retrievalModel").value,encoder_options:configuredEncoderOptions(),use_relationship_model:$("useTrainedRelationship").checked,pricing:configuredPricing(),use_llm:$("useLlm").checked});selected=null;detailKey="";setActive(run);await loadSaved();}catch(error){notice(error.message,true);}finally{startingComparison=false;updateSelectionSummary();}});
$("cancelButton").addEventListener("click",async()=>{try{setActive(await api(`/api/runs/${current.run_id}/cancel`,{}));}catch(error){notice(error.message,true);}});
$("swap").addEventListener("click",()=>{resetTrialSearches();const a=$("trialA").value;$("trialA").value=$("trialB").value;$("trialB").value=a;resetTrialSearches();});
$("savedRuns").addEventListener("change",async event=>{if(!event.target.value)return;try{selected=null;detailKey="";await openRun(await api("/api/runs/"+event.target.value));}catch(error){notice(error.message,true);}});
$("resultFilter").addEventListener("change",()=>current&&renderRows());$("searchResults").addEventListener("input",()=>current&&renderRows());
function updateInputSummary(run=null){$("useCatalog").hidden=!uploaded;const root=$("inputSummary");root.replaceChildren();if(run){$("inputSource").value=run.dataset_id?"upload":"catalog";root.append(node("strong",run.dataset_id?"Using uploaded criteria":"Using the saved trial dataset"),node("p",`Current comparison: ${run.trial_a} · ${run.title_a||""}: ${run.criteria_a.length} criteria ↔ ${run.trial_b} · ${run.title_b||""}: ${run.criteria_b.length} criteria`));return;}if(uploaded){root.append(node("strong","Using your uploaded files only"),node("p",uploaded.files.join(", ")));for(const t of uploaded.trials){root.append(node("p",`${t.title}: ${t.criteria} criteria`));const preview=node("div",undefined,"upload-preview");preview.append(node("strong","Uploaded source preview"));for(const text of t.preview||[])preview.append(node("p",text));root.append(preview);}if(uploaded.trials.length<2)root.append(node("p","Upload both trials together, or use the separate Trial A / Trial B upload fields."));}else if($("inputSource").value==="upload"){root.append(node("strong","Your uploaded criteria are not ready yet"),node("p","Choose your files above and select Use uploaded criteria. The saved trial dataset is not used in this mode."));}else {const count=catalogTrials.reduce((sum,t)=>sum+t.criteria,0);root.append(node("strong",`Saved trial dataset · ${catalogTrials.length} trials · ${count.toLocaleString()} criteria`),node("p","Choose Trial A and Trial B below, then click Compare trials. Choose Upload extracted criteria to use your own files instead."));}}
function clearRunView(){viewEpoch++;if(polling)clearTimeout(polling);current=null;selected=null;detailKey="";localStorage.removeItem("trialign-last-run");$("workspace").hidden=true;$("emptyState").hidden=false;$("exportButton").hidden=true;$("cancelButton").disabled=true;$("savedRuns").value="";for(const id of ["trialA","trialB","trialSearchA","trialSearchB","inputSource","swap","useCatalog","importButton","prepareUpload","uploadMode","chooseCombined","chooseA","chooseB","savedRuns"]){$(id).disabled=false;}$("cancelButton").textContent="Stop comparison";updateWorkspaceNavigation();}
function selectUploaded(data,{clear=true}={}){$("inputSource").value="upload";uploaded=data;if(clear)clearRunView();trialOptions(data.trials);if(data.trials.length>=2){$("trialA").value=data.trials[0].trial_id;$("trialB").value=data.trials[1].trial_id;}else{$("trialA").value=data.trials[0]?.trial_id||"";$("trialB").value="";}resetTrialSearches();updateInputSummary();}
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
    catalogTrials=data.trials;$("inputSource").value="catalog";uploaded=null;localStorage.removeItem("trialign-upload");trialOptions(catalogTrials);
  }
  setActive(run);
}
$("importButton").addEventListener("click",()=>{$("inputSource").value="upload";chooseInputSource();});
$("uploadMode").addEventListener("change",()=>{const separate=$("uploadMode").value==="separate";$("combinedUpload").hidden=separate;$("separateUpload").hidden=!separate;});
for(const [button,input,side,label]of [["chooseCombined","fileInput","combined","combinedFiles"],["chooseA","fileInputA","A","filesA"],["chooseB","fileInputB","B","filesB"]]){$(button).addEventListener("click",()=>$(input).click());$(input).addEventListener("change",event=>{pendingFiles[side]=Array.from(event.target.files);$(label).textContent=pendingFiles[side].map(f=>f.name).join(", ")||"No files selected.";event.target.value="";});}
async function filePayload(file,side){if(file.size>15000000)throw Error("Upload limit is 15 MB total.");const content_base64=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(",")[1]);reader.onerror=reject;reader.readAsDataURL(file);});return {filename:file.name,content_base64,side};}
$("prepareUpload").addEventListener("click",async()=>{const button=$("prepareUpload");button.disabled=true;try{const separate=$("uploadMode").value==="separate";if(separate&&(!pendingFiles.A.length||!pendingFiles.B.length))throw Error("Choose files for both Trial A and Trial B.");const chosen=separate?[...pendingFiles.A.map(file=>({file,side:"A"})),...pendingFiles.B.map(file=>({file,side:"B"}))]:pendingFiles.combined.map(file=>({file,side:""}));if(!chosen.length)throw Error("Choose a workbook or criteria files first.");if(chosen.reduce((sum,x)=>sum+x.file.size,0)>15000000)throw Error("Upload limit is 15 MB total.");const files=await Promise.all(chosen.map(x=>filePayload(x.file,x.side)));const result=await api("/api/import",{files,text_column:$("textColumn").value.trim(),trial_column:$("trialColumn").value.trim(),role:$("uploadRole").value});selectUploaded(result);$("uploadPanel").hidden=true;notice(`Ready: ${result.record_count} uploaded criteria across ${result.trials.length} trials. ${result.trials.length===2?"Both trials selected automatically.":"Choose the trials to compare."} ${result.warnings.join(" ")}`);}catch(error){notice(error.message,true);}finally{button.disabled=false;}});
$("useCatalog").addEventListener("click",async()=>{
  if(current&&running(current)){notice("Stop the current comparison before switching inputs.",true);return;}
  const button=$("useCatalog"),epoch=++viewEpoch;
  button.disabled=true;button.textContent="Loading saved trial dataset…";
  try{
    const data=await api("/api/trials");
    if(epoch!==viewEpoch)return;
    if(!data.trials.length)throw Error("The saved trial dataset is not available on this computer. Your uploaded inputs remain selected.");
    clearRunView();catalogTrials=data.trials;$("inputSource").value="catalog";uploaded=null;
    localStorage.removeItem("trialign-upload");
    pendingFiles={combined:[],A:[],B:[]};
    for(const id of ["combinedFiles","filesA","filesB"]){$(id).textContent="No files selected.";}
    $("uploadPanel").hidden=true;
    trialOptions(catalogTrials);updateSelectionSummary();
    updateInputSummary();notice(`Saved trial dataset loaded: ${catalogTrials.length} trials. Select two trials below to compare.`);
    $("trialSearchA").focus();
  }catch(error){notice(error.message,true);}
  finally{button.disabled=false;button.textContent="Use saved trial dataset instead";}
});
function configuredScoringSettings(){
  const input=$("unmatchedPenalty"),value=input.valueAsNumber;
  if(input.value.trim()===""||!Number.isFinite(value)||value<0||value>1)throw Error("Enter a deduction for unmatched criteria between 0 and 1.");
  return {unmatched_penalty:value,importance:$("importanceMode").value};
}
function configuredCallLimit(){
  if($("unlimitedCalls").checked)return null;
  const value=$("callLimit").valueAsNumber;
  if(!Number.isInteger(value)||value<0)throw Error("Enter a whole-number request limit of 0 or more, or select No request limit in Details & review.");
  return value;
}
function configuredTimeLimit(){
  const minutes=$("timeBudgetMinutes").valueAsNumber;
  if(!Number.isInteger(minutes)||minutes<1||minutes>60)throw Error("Enter a maximum comparison duration from 1 to 60 whole minutes.");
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
  const integer=(id,min,max)=>{const value=Number($(id).value);if(!Number.isInteger(value)||value<min||value>max)throw Error("Matching setting is outside its allowed range: "+$(id).parentElement.textContent.trim());return value;};
  const bm25=$("retrievalModel").value==="bm25",minScore=Number($("encoderMinScore").value);
  if(!Number.isFinite(minScore)||minScore<(bm25?0:-1)||(!bm25&&minScore>1))throw Error(bm25?"BM25 threshold must be nonnegative.":"The minimum matching score must be between -1 and 1.");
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
      if(!$(id).value.trim())throw Error("Choose a model for both the agreement assessment and the second check.");
    }
    $("settingsValidation").hidden=true;
    return true;
  }catch(error){$("settingsValidation").textContent=error.message;$("settingsValidation").hidden=false;return false;}
}
function closeProviderSettings(){if(saveProviderSettings())notice("Settings saved for new comparisons in this browser session.");}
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
  add("Comparison identifier",current.run_id);add("Saved file",current.file_name);
  add("Scoring-method version",current.trial_score?.version);const scoring=current.trial_score?.settings||{};add("Importance method",({trained_mpnet:"Local trained importance model (MPNet)",trained_tfidf:"Earlier wording-based importance model (TF–IDF)",llm_two_layer:"Online AI importance",manual:"Reviewer-entered importance",equal:"Equal weights"}[scoring.importance]||scoring.importance));add("Deduction for criteria without a match (0–1)",scoring.unmatched_penalty);
  if(settings?.importance_artifact){add("Importance model status","Experimental: non-expertly reviewed importance labels");add("Importance-model file identifier",settings.importance_artifact.artifact_sha256);add("Time estimating importance on this computer (seconds)",metrics?.importance_seconds);}
  add("Note",current.note||"None");add("Original technical status message",current.message);add("Original scoring-method message",current.trial_score?.message);
  if(current.display_status)add("Display status",current.display_status);
  add("Scoring normalization","Within-trial weights sum to 1; each trial contributes 50%");
  add("Criterion-matching method",({tfidf:"Shared-word matching (TF–IDF)",biolord:"Clinical-language matching (BioLORD)",mpnet:"General-language matching (MPNet)",biobert:"Biomedical text matching (BioBERT)",bm25:"Shared-word matching (BM25)",trained:"Registered experimental matching model"}[settings?.retrieval_model||current.encoder]||settings?.retrieval_model||current.encoder));
  const encoder=current.encoder_metadata||settings?.encoder_metadata;
  if(encoder){add("Matching-model version",encoder.revision||"Not applicable");add("Technical matching settings",JSON.stringify(encoder.options||{}));add("Matching text-format version",encoder.serializer||"Not recorded");add("Reused previously calculated text features",encoder.cache_hit?"Yes":"No");add("Matching text limit (tokens)",encoder.effective_max_seq_length);}
  if(settings?.relationship_artifact)add("Earlier relationship-model file identifier",settings.relationship_artifact.artifact_sha256);
  if(encoder?.testing_only||settings?.relationship_artifact?.testing_only)add("Model status","Earlier experimental model; independent clinical validation is pending");
  add("Selected agreement assessor",settings?.judge_model||current.model);
  add("Selected second-check model",settings?.critic_model||current.critic_model);
  add("Agreement model used",current.model||(settings?"Not used":"Not recorded"));
  add("Second-check model used",current.critic_model||(settings?"Not used":"Not recorded"));
  add("Model versions reported by the service",current.resolved_models?.length?current.resolved_models.join(", "):"None reported");
  add("Online AI assessment enabled",(settings?settings.use_llm:current.use_llm)?"Yes":"No");
  add("Online AI request limit",current.max_model_calls??"Unlimited");add("Maximum duration",`${current.max_seconds/60} minutes`);
  add("Maximum pairs to assess",current.requested_pair_limit===0?"All identified criterion pairs":current.requested_pair_limit);
  for(const [key,label] of [["elapsed_seconds","Total elapsed"],["retrieval_seconds","Finding criterion pairs"],["execution_seconds","Assessing the comparison"],["worker_thread_cpu_seconds","Local worker CPU"],["api_request_seconds","API request time"]]){
    add(label,metrics?.[key]===undefined?"Not recorded":`${metrics[key].toFixed(2)} seconds`);
  }
  add("Text sent / returned (tokens)",`${current.usage?.input_tokens??0} / ${current.usage?.output_tokens??0}`);
  add("Estimated online service cost",cost?.estimated_api_cost_usd==null?"Unavailable":`$${cost.estimated_api_cost_usd.toFixed(6)} USD`);
  if(cost?.estimated_api_cost_usd==null&&cost?.known_api_cost_usd!==undefined)add("Known online service subtotal",`$${cost.known_api_cost_usd.toFixed(6)} USD (partial)`);
  if(cost?.reasons?.length)add("Cost unavailable because",cost.reasons.join(" "));
  if(settings?.pricing)for(const agent of ["judge","critic"]){
    const rates=settings.pricing.rates[agent];
    add(`${agent==="judge"?"Agreement assessor":"Second check"}: sent / reused / returned text, USD per million tokens`,[rates.input_per_million,rates.cached_input_per_million,rates.output_per_million].map(v=>v===null?"Unknown":v).join(" / "));
  }
  add("Cost scope",cost?.scope||"No cost metadata was recorded for this historical run.");
  add("Local processor",metrics?.local_device);const platform=[metrics?.platform,metrics?.machine,metrics?.python_version?"Python "+metrics.python_version:null].filter(Boolean).join("; ");add("Computer environment",platform||"Not recorded");
  add("Created / finished",`${current.created_at} / ${current.finished_at||"In progress"}`);
}
$("unlimitedCalls").addEventListener("change",()=>{$("callLimit").disabled=$("unlimitedCalls").checked;});
initializeCallSettings();
$("providerSettingsButton").addEventListener("click",()=>{showPage("setup",{focus:true});$("providerSettings").scrollIntoView({behavior:"smooth",block:"start"});});
$("closeProviderSettings").addEventListener("click",closeProviderSettings);

function resetComparisonForm(){
  current=null;selected=null;detailKey="";uploaded=null;pendingFiles={combined:[],A:[],B:[]};
  if(polling)clearTimeout(polling);
  for(const key of ["trialign-last-run","trialign-upload","trialign-reviewer"])localStorage.removeItem(key);
  for(const id of ["trialA","trialB","trialSearchA","trialSearchB","textColumn","trialColumn","pairLimit","searchResults","contributionSearch"])$(id).value="";
  $("criterionPathOrder").value="topic";$("criterionPathZoom").value="1";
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
    $("providerState").textContent=health.llm_configured?`· ${health.model}`:"· no service key; local assessment only";
    $("useLlm").checked=health.llm_configured;$("settingsCredentialStatus").textContent=health.llm_configured?"Configured on this computer":"Not configured; local methods remain available";
    for(const model of health.retrieval_models||[]){const option=[...$("retrievalModel").options].find(o=>o.value===model.id);if(option){option.disabled=!model.available;option.title=model.available?"Finds potentially related requirements; agreement is assessed separately.":"This matching method is not installed or configured on this computer.";option.textContent=model.id==="tfidf"?"Shared-word matching (TF–IDF)":model.id==="biolord"?"Clinical-language matching (BioLORD)":model.label;}if(model.id==="trained")$("useTrainedRelationship").disabled=!model.available;}
    const pilot=health.retrieval_models?.find(m=>m.id==="trained"&&m.available&&m.testing_only);$("pilotModelNotice").hidden=!pilot;
    for(const mode of ["trained_mpnet","trained_tfidf"]){const option=[...$("importanceMode").options].find(o=>o.value===mode),cap=health.importance_predictor,model=mode.replace("trained_","");option.disabled=!cap?.available||!(cap.models||["mpnet","tfidf"]).includes(model);option.title=cap?.available?"Research importance estimates; independent clinical validation is pending.":"This local model is not enabled. See the README setup instructions.";if(model==="mpnet"&&cap?.available)option.textContent=cap.frozen_encoder===false?"Local trained importance model (MPNet)":"Earlier local importance model (MPNet)";}
    $("importanceMode").value=health.scoring_defaults?.importance||"llm_two_layer";
    $("importancePilotNotice").hidden=false;
    if(!health.importance_predictor?.available)$("importancePilotNotice").textContent="No local trained importance model is enabled. See the README setup instructions, or choose online AI, manual importance or equal weights.";
    setProviderModelChoices({models:[health.model,health.critic_model||health.model],source:"configured",pending:true,message:"Configured model names are shown while online availability is checked."});refreshProviderModelChoices();
    $("capabilities").textContent="The workflow checks the source text, applies supported numerical rules, obtains separate AI assessments for contextual cases, and saves the steps for review. Technical identifiers remain in each assessment’s audit record.";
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
function importanceRankTotal(item){
  if(item?.ranked_criteria!=null)return item.ranked_criteria;
  return current?.trial_score?.importance?.filter(row=>row.side===item?.side&&severityKnown(row)).length||null;
}
function importanceRankValue(item){return severityKnown(item)?item.current_rank??item.rank??null:null;}
function importanceRankText(item){
  if(!severityKnown(item))return "Not ranked";
  const total=importanceRankTotal(item),denominator=total?` / ${total}`:"";
  if(item.current_rank!=null)return `Rank ${item.current_rank}${denominator} in Trial ${item.side}`;
  return item.rank!=null?`Proposed ${item.rank}${denominator} in Trial ${item.side}`:"Rank not available";
}
function importanceDisplay(item){return `Importance score (0–1) ${severityText(item)} · ${importanceRankText(item)}`;}
function severityOrigin(item){if(item?.method?.startsWith("trained_importance_"))return "Estimated by the local trained model · research use";return item?.method==="human_importance"?"Saved reviewer assessment":item?.method==="llm_two_layer"&&item.importance!=null?"Proposed by online AI · needs clinical review":item?.method==="equal_baseline"?"Equal weight: importance not assessed":"Temporary equal weight: importance not assessed";}
function unitSeverity(unit){return (unit.importance_values||[]).map(item=>`${item.side||unitSide(unit)}: ${severityText(item)}${item.current_rank!=null?` (rank ${item.current_rank})`:""}`).join(" · ");}
function selectScoreUnit(unit,id=null,scroll=true){
  reviewPanelOpen=true;closePointPreview();closePathPreview();
  selectedScoreUnit=unit.unit_id;selectedCriterionId=id||unit.criterion_ids[0];
  renderImpactRows();renderCriterionMap();renderUnmatchedRows();renderCriterionPath();renderScoreDetail();
  if(scroll){if(!$("runConsole").open)openRunConsole();}if(scroll)$("scoreDetail").scrollIntoView({behavior:"smooth",block:"start"});
}
function renderTrialScore(){
  const score=current.trial_score;if(!score)return;
  $("trialScoreValue").textContent=score.estimate==null?"Not available":`${score.estimate.toFixed(1)} / 100`;
  $("trialScoreRange").textContent=score.estimate==null?score.message:`${score.status==="reviewed"?"Includes saved review decisions":"Preliminary score"} · ${score.unmatched_summary?.unverified_count||0} criteria have no confirmed match. Check for requirements the matching step may have missed.`;renderScoreBounds();
  const ablation=current.weighting_comparison,ablationRoot=$("weightingComparison");
  ablationRoot.replaceChildren();
  if(ablation){
    const change=ablation.difference_points,kind=change==null?"unknown":Math.abs(change)<.005?"equal":change>0?"increase":"decrease";
    const headline=node("p",undefined,"weighting-change "+kind);headline.append(node("strong",kind==="unknown"?"Unavailable":kind==="equal"?"Equal":kind==="increase"?"Increased":"Decreased"));if(change!=null)headline.append(node("span",` by ${Math.abs(change).toFixed(2)} score points`));ablationRoot.append(headline,node("p","Compared with giving every criterion equal weight."));
    if(ablation.importance_mode==="equal")ablationRoot.append(node("p","Every criterion currently has equal weight. Choose a trained model, online AI or your own importance values to examine weighting."));
    else if(ablation.unassessed_importance)ablationRoot.append(node("p",`${ablation.unassessed_importance} importance values are missing and temporarily use equal weight. Interpret this weighting comparison as incomplete.`));
  }
  $("trialScoreMessage").textContent=score.estimate==null?score.message:"Within-trial weights sum to 1; Trial A and Trial B each contribute 50%. Repeated copies of the same extracted requirement are counted once. Different requirements extracted from the same paragraph remain separate. The source text and saved reviews are retained.";
  $("scoreMode").textContent=score.settings?.importance==="equal"?"Equal-weight comparison · importance not assessed":"Importance-weighted eligibility comparison";
  const missing=score.unassessed_importance||0;
  $("scoreDataWarning").hidden=missing===0&&score.settings?.importance!=="equal";
  $("scoreDataWarning").textContent=score.settings?.importance==="equal"?"Every criterion has equal weight. Individual importance has not been assessed.":`${missing} importance values are missing. The calculation temporarily uses raw importance 1 for each, then normalizes within trial; review them before interpreting the score.`;
  if(score.settings?.importance?.startsWith("trained_")){$("scoreDataWarning").hidden=false;$("scoreDataWarning").textContent="Importance was estimated by a model trained on non-expertly reviewed importance labels. Independent clinical validation is pending."+(missing?` ${missing} importance values remain missing.`:"");}
  const truncated=Object.values(current.importance_assessments||{}).reduce((n,a)=>n+(a.truncated_inputs||0),0);
  if(truncated){$("scoreDataWarning").hidden=false;$("scoreDataWarning").textContent+=` ${truncated} criteria were longer than this model’s text limit; their later text was not used for importance prediction.`;}
  const failures=Object.entries(current.importance_assessments||{}).filter(([,assessment])=>assessment.error).map(([side,assessment])=>`Trial ${side.toUpperCase()}: ${assessment.message||"Importance could not be estimated."}`);
  if(failures.length){$("scoreDataWarning").hidden=false;$("scoreDataWarning").textContent+=" "+failures.join(" ");}
  const legend=$("trialLegend");legend.replaceChildren();
  for(const side of ["A","B"]){const entry=node("div",undefined,"trial-key trial-"+side.toLowerCase());entry.append(node("span",side,"trial-badge"),node("span",trialCaption(side,true)));legend.append(entry);}
  const units=score.contributions;
  if(!units.some(u=>u.unit_id===selectedScoreUnit)){
    selectedScoreUnit=null;selectedCriterionId=null;reviewPanelOpen=false;
  }
  renderImpactRows();renderCriterionMap();renderUnmatchedRows();renderCriterionPath();renderScoreDetail();
}
function renderImpactRows(){
  const score=current.trial_score,root=$("scoreRows");root.replaceChildren();
  const filter=$("contributionFilter").value||"all",query=$("contributionSearch").value.trim().toLowerCase();
  const units=score.contributions.filter(unit=>{
    const side=unitSide(unit);
    return (filter==="all"||filter==="matched"&&unit.kind==="matched"||filter==="unmatched-a"&&unit.kind==="unmatched"&&side==="A"||filter==="unmatched-b"&&unit.kind==="unmatched"&&side==="B"||filter==="unassessed"&&unit.importance_values.some(item=>!severityKnown(item)))&&(!query||`${unit.title} ${unit.sources.join(" ")}`.toLowerCase().includes(query));
  }).sort((a,b)=>Math.abs(b.contribution)-Math.abs(a.contribution)||a.unit_id.localeCompare(b.unit_id));
  const requested=Number($("impactRange").value),scale=$("impactRange").value&&Number.isFinite(requested)&&requested>0?Math.min(50,requested):50;
  $("impactRange").placeholder="50";if($("impactRangeStatus"))$("impactRangeStatus").textContent=`Current view: −${scale} to +${scale} score points. Magnified range for this comparison: ±${magnifiedBarRange(score.contributions)}.`;$("impactScale").textContent="Change in score points · 0 = no change from the reference";
  for(const unit of units){
    const side=unitSide(unit),uncertain=unit.uncertain||unit.importance_values.some(item=>!severityKnown(item));
    const row=node("button",undefined,`impact-row trial-${side.toLowerCase()}${selectedScoreUnit===unit.unit_id?" selected":""}${uncertain?" uncertain":""}`);row.type="button";
    row.setAttribute("aria-pressed",String(selectedScoreUnit===unit.unit_id));
    const label=node("span",undefined,"impact-label");label.append(node("strong",unit.title),node("span",unit.kind==="matched"?"Paired criteria · A ↔ B":`${trialCaption(side)} · no identified match`,"impact-provenance"),node("span",`Importance ${unitSeverity(unit)} · ${unit.method==="assignment_gap"?"assumed agreement":"agreement"} ${unit.estimated_agreement.toFixed(2)} / 1 (midpoint 0.50)`,"impact-severity"));
    const track=node("span",undefined,"impact-track"),bar=node("span",undefined,"impact-bar");
    const width=50*Math.min(1,Math.abs(unit.contribution)/scale);bar.style.width=`${width}%`;bar.style.left=`${unit.contribution<0?50-width:50}%`;track.append(bar);const axis=node("span",undefined,"bar-number-line");for(const value of [-scale,0,scale])axis.append(node("span",`${value>0?"+":""}${value.toFixed(2)}`));const display=node("span",undefined,"bar-with-axis");display.append(track,axis);if(Math.abs(unit.contribution)>scale){display.append(node("span","Bar clipped to range; full value shown at right","cell-note"));}
    row.append(label,display,node("span",`${unit.contribution>=0?"+":""}${unit.contribution.toFixed(2)}`,"impact-value"));
    row.title=`${unit.sources.join(" ↔ ")} · ${uncertain?"Some information still needs review":"Computer assessment available"}`;
    row.addEventListener("click",()=>selectScoreUnit(unit));root.append(row);
  }
  if(!units.length)root.append(node("p","No criteria match the current filters."));
  const total=score.contributions.reduce((sum,u)=>sum+u.contribution,0);
  $("scoreReconciliation").textContent=score.estimate==null?"":`50.00 reference ${total<0?"−":"+"} ${Math.abs(total).toFixed(2)} = ${score.estimate.toFixed(2)}. Bars show additions or deductions in score points. All bars use the same scale. Dashed outlines identify items that still need review.`;
}
function renderUnmatchedRows(){
  const score=current.trial_score,summary=score.unmatched_summary;
  const sourceOrder=new Map([...current.criteria_a,...current.criteria_b].map((row,index)=>[row.criterion_id,index]));
  const defaultOrder=(a,b)=>unitSide(a).localeCompare(unitSide(b))||(sourceOrder.get(a.criterion_ids[0])??Infinity)-(sourceOrder.get(b.criterion_ids[0])??Infinity)||a.unit_id.localeCompare(b.unit_id);
  const units=score.contributions.filter(u=>u.kind==="unmatched").sort(defaultOrder);
  renderUnmatchedAccounting(score,summary);
  const allUnits=units.length,trialFilter=$("unmatchedTrial").value,textFilter=$("unmatchedText").value.trim().toLowerCase();
  const filtered=units.filter(u=>(!trialFilter||unitSide(u)===trialFilter)&&(!textFilter||`${u.title} ${u.sources.join(" ")}`.toLowerCase().includes(textFilter)));
  const rankOrder=$("unmatchedRankOrder").value,importanceOrder=$("unmatchedImportanceOrder").value,weightOrder=$("unmatchedWeightOrder").value;
  if(rankOrder||importanceOrder||weightOrder){
    const direction=rankOrder?(rankOrder==="most"?1:-1):(importanceOrder||weightOrder)==="min"?1:-1;
    filtered.sort((a,b)=>{const sideOrder=unitSide(a).localeCompare(unitSide(b));if(sideOrder)return sideOrder;
      const av=rankOrder?importanceRankValue(a.importance_values[0]):importanceOrder?a.importance_values[0]?.importance:a.importance_share_percent;
      const bv=rankOrder?importanceRankValue(b.importance_values[0]):importanceOrder?b.importance_values[0]?.importance:b.importance_share_percent;
      if(av==null)return bv==null?defaultOrder(a,b):1;if(bv==null)return -1;
      return direction*(av-bv)||defaultOrder(a,b);
    });
  }
  $("unmatchedFilterSummary").textContent=`Showing ${filtered.length} of ${allUnits} criteria without an identified match. Trial A first, then Trial B. Default keeps original criterion order; rank and Min/Max sorting stay within each trial. Criteria without a rank appear last.`;
  const a=units.filter(u=>unitSide(u)==="A").length,b=units.length-a;
  $("unmatchedSummary").textContent=`Trial A: ${a} unmatched · Trial B: ${b} unmatched. “Unmatched” means no counterpart was assigned; check the source before concluding the rule is absent.`;
  const root=$("unmatchedRows");root.replaceChildren();
  for(const unit of filtered){
    const side=unitSide(unit),item=unit.importance_values[0],row=node("tr",undefined,`trial-${side.toLowerCase()}${selectedScoreUnit===unit.unit_id?" selected":""}`);
    const trial=node("td");trial.append(node("span",trialCaption(side),"trial-pill"));
    const criterion=node("td"),button=node("button",undefined,"criterion-link");button.type="button";button.append(node("strong",unit.title),node("span",unit.sources[0],"criterion-excerpt"));button.addEventListener("click",()=>selectScoreUnit(unit));criterion.append(button);
    const total=importanceRankTotal(item),rank=node("td"),rankValue=importanceRankValue(item);rank.append(node("strong",rankValue!=null?`${item.current_rank!=null?"":"Proposed "}${rankValue}${total?` / ${total}`:""}`:"Not ranked"),node("span",`In Trial ${side}${total?` · ${total} assessed criteria, including paired criteria`:""}`,"cell-note"));
    const severity=node("td");severity.append(node("strong",severityText(item),"severity-number"),node("span",severityOrigin(item),"cell-note"));
    const share=node("td");share.append(node("strong",`${(unit.importance_share_percent||0).toFixed(2)}%`),node("span",unit.uncertain?"Check for a missed match":"Saved comparison review","cell-note"));
    row.append(trial,criterion,rank,severity,share);root.append(row);
  }
  if(!filtered.length){const row=node("tr"),cell=node("td",allUnits?"No criteria without a match satisfy the current filters.":"Every criterion has an identified pair. Differences between the paired requirements can still reduce similarity.");cell.colSpan=5;row.append(cell);root.append(row);}
}
// All paths use the same fixed total importance. Display order never changes the endpoint.
function buildCriterionPath(score,order="topic"){
  if(score?.estimate==null)return null;
  const units=[...score.contributions];
  if(units.some(u=>!Number.isFinite(u.loss_by_trial?.A)||!Number.isFinite(u.loss_by_trial?.B)))return null;
  units.sort(order==="impact"?(a,b)=>b.similarity_loss_points-a.similarity_loss_points||a.unit_id.localeCompare(b.unit_id):(a,b)=>a.title.localeCompare(b.title,undefined,{sensitivity:"base",numeric:true})||a.unit_id.localeCompare(b.unit_id));
  let lossA=0,lossB=0;
  const points=[{index:0,A:100,B:100,combined:100,unit:null}];
  for(const unit of units){
    lossA+=unit.loss_by_trial.A;lossB+=unit.loss_by_trial.B;
    points.push({index:points.length,A:100-lossA,B:100-lossB,combined:100-lossA-lossB,unit});
  }
  if(Math.abs(100-lossA-lossB-score.estimate)>1e-6)return null;
  return {points,lossA,lossB,endpoint:100-lossA-lossB};
}
let pathPreviewTimer=null;
function closePathPreview(){clearTimeout(pathPreviewTimer);const preview=$("criterionPathPopover");if(preview)preview.hidden=true;}
function schedulePathPreviewClose(){clearTimeout(pathPreviewTimer);pathPreviewTimer=setTimeout(closePathPreview,220);}
function showPathPreview(point,previous,item,anchor,event){
  closePointPreview();clearTimeout(pathPreviewTimer);
  const preview=$("criterionPathPopover"),u=point.unit,side=item.side;
  const record=byId(item.criterion_id),loss=u.loss_by_trial[side];
  const gap=Math.abs(point.A-point.B),oldGap=Math.abs(previous.A-previous.B),gapChange=gap-oldGap;
  preview.replaceChildren();preview.className="point-popover trial-"+side.toLowerCase();
  preview.append(node("p",trialCaption(side,true),"eyebrow"),node("h3",record.entity),node("p",record.source,"point-preview-text"));
  preview.append(node("p",`${u.kind==="matched"?"Paired criterion":"Criterion without an identified match"} · ${importanceDisplay(item)} · ${severityOrigin(item)}`,"point-preview-summary"));
  preview.append(node("p",`Change at this dot: −${loss.toFixed(3)} score points. Trial ${side} path now ${point[side].toFixed(2)}.`,"path-change"));
  preview.append(node("p",`Difference between the lines: ${gap.toFixed(3)} points; ${Math.abs(gapChange)<1e-9?"unchanged at this step":`${gapChange>0?"widens":"narrows"} by ${Math.abs(gapChange).toFixed(3)}`}. Total estimated score reduction for this criterion comparison: ${u.similarity_loss_points.toFixed(3)} points.`,"point-preview-summary"));
  if(u.uncertain||!severityKnown(item))preview.append(node("p","The agreement value, matching result or importance still needs review.","point-preview-summary"));
  const button=node("button","Review / edit criterion","primary");button.type="button";button.addEventListener("click",()=>selectScoreUnit(u,item.criterion_id));preview.append(button);
  preview.hidden=false;const rect=anchor.getBoundingClientRect(),size=preview.getBoundingClientRect();
  const px=event?.clientX||rect.right,py=event?.clientY||rect.top;
  preview.style.left=`${Math.max(12,Math.min(px+12,window.innerWidth-size.width-12))}px`;
  preview.style.top=`${Math.max(document.querySelector("header").getBoundingClientRect().height+12,Math.min(py+12,window.innerHeight-size.height-12))}px`;
  $("criterionPathHover").textContent=`Trial ${side}: ${record.entity}. ${record.source}. ${importanceDisplay(item)}. Change minus ${loss.toFixed(3)} points. Difference between the lines ${gap.toFixed(3)} points.`;
}
function renderCriterionPath(){
  closePathPreview();
  const root=$("criterionPath");root.replaceChildren();
  const path=buildCriterionPath(current.trial_score,$("criterionPathOrder").value);
  if(!path){root.append(node("p",current.trial_score?.estimate==null?"The criterion path becomes available when a score can be calculated.":"Restart the Python server to load criterion-path accounting for this saved comparison."));$("criterionPathSummary").textContent="";return;}
  if(pathView.runId!==current.run_id)pathView={runId:current.run_id,x:0,y:0,zoom:1,svg:null,apply:null};
  const zoom=1;
  const points=path.points,n=points.length-1,width=1100*zoom,height=400,left=65,right=35,top=25,bottom=310;
  const x=i=>left+(width-left-right)*i/Math.max(1,n),y=value=>top+(100-value)*(bottom-top)/100;
  const svg=svgNode("svg",{viewBox:`0 0 ${width} ${height}`,tabindex:0,role:"group","aria-label":"Two dotted criterion paths. Blue for Trial A, orange for Trial B. Hover or focus a dot for its criterion and score change."});
  svg.style.width=`${100*zoom}%`;svg.style.height="400px";
  svg.append(svgNode("title",{},"Trial criterion paths and per-criterion score changes"));
  for(const value of [0,25,50,75,100])svg.append(svgNode("line",{x1:left,y1:y(value),x2:width-right,y2:y(value),stroke:"#e0e6ea"}),svgNode("text",{x:left-10,y:y(value)+4,"text-anchor":"end"},String(value)));
  svg.append(svgNode("path",{d:`M ${left} ${top} V ${bottom} H ${width-right}`,stroke:"#8b969e",fill:"none"}));
  for(const tick of [...new Set([0,Math.round(n/4),Math.round(n/2),Math.round(3*n/4),n])])svg.append(svgNode("text",{x:x(tick),y:bottom+23,"text-anchor":"middle"},String(tick)));
  svg.append(svgNode("text",{x:width/2,y:bottom+53,"text-anchor":"middle"},"Comparison step"),svgNode("text",{x:18,y:165,transform:"rotate(-90 18 165)","text-anchor":"middle"},"Remaining points"));
  for(const [side,color]of [["A","#2475b0"],["B","#c77624"]])svg.append(svgNode("polyline",{points:points.map(p=>`${x(p.index)},${y(p[side])}`).join(" "),fill:"none",stroke:color,"stroke-width":2.2,"stroke-dasharray":"1 6","stroke-linecap":"round","data-path-series":side}));
  for(const point of points.slice(1))for(const item of point.unit.importance_values){
    const u=point.unit,side=item.side,record=byId(item.criterion_id),previous=points[point.index-1];
    const overlap=u.kind==="matched"&&Math.abs(y(point.A)-y(point.B))<8;
    const selected=item.criterion_id===selectedCriterionId&&u.unit_id===selectedScoreUnit;
    const radius=selected?7:overlap?(side==="A"?5.5:3):4;
    const color=side==="A"?"#2475b0":"#c77624",uncertain=u.uncertain||!severityKnown(item);
    const marker=svgNode("circle",{cx:x(point.index),cy:y(point[side]),r:radius,fill:uncertain?"white":color,stroke:color,"stroke-width":selected?2.5:1.8,tabindex:0,role:"button",class:`path-marker trial-${side.toLowerCase()}`,"data-base-r":radius,"data-path-index":point.index,"data-path-side":side,"data-criterion-id":item.criterion_id,"aria-pressed":String(selected),"aria-controls":"criterionPathPopover","aria-haspopup":"dialog","aria-label":`Trial ${side}, ${record.entity}, change minus ${u.loss_by_trial[side].toFixed(3)} points. Select to review.`});
    marker.append(svgNode("title",{},`Trial ${side}: ${record.entity}\n${record.source}\nChange: −${u.loss_by_trial[side].toFixed(3)} points · ${importanceDisplay(item)}`));
    marker.addEventListener("mouseenter",event=>{if(!pathDragging)showPathPreview(point,previous,item,marker,event);});marker.addEventListener("mouseleave",schedulePathPreviewClose);
    marker.addEventListener("focus",event=>showPathPreview(point,previous,item,marker,event));
    marker.addEventListener("blur",event=>{if(!$("criterionPathPopover").contains(event.relatedTarget))schedulePathPreviewClose();});
    marker.addEventListener("click",()=>{if(Date.now()>pathIgnoreClickUntil)selectScoreUnit(u,item.criterion_id);});
    marker.addEventListener("keydown",event=>{if(["Enter"," "].includes(event.key)){event.preventDefault();selectScoreUnit(u,item.criterion_id);}if(["ArrowLeft","ArrowRight"].includes(event.key)){event.preventDefault();event.stopPropagation();const dots=[...svg.querySelectorAll(`[data-path-side="${side}"]`)];const at=dots.indexOf(marker);dots[Math.max(0,Math.min(dots.length-1,at+(event.key==="ArrowLeft"?-1:1)))]?.focus();}if(event.key==="Escape")closePathPreview();});
    svg.append(marker);
  }
  root.append(svg);pathView.svg=svg;
  pathView.apply=()=>{svg.setAttribute("viewBox",`${pathView.x} ${pathView.y} ${1100/pathView.zoom} ${400/pathView.zoom}`);for(const marker of svg.querySelectorAll(".path-marker"))marker.setAttribute("r",Number(marker.getAttribute("data-base-r"))/pathView.zoom);$("criterionPathZoomLevel").textContent=`${Math.round(pathView.zoom*100)}%`;};
  installPathNavigation(svg);pathView.apply();
  const pairs=points.slice(1).filter(p=>p.unit.kind==="matched").length,unmatched=n-pairs;
  $("criterionPathSummary").textContent=`${pairs} matched ${pairs===1?"pair":"pairs"} + ${unmatched} unmatched ${unmatched===1?"criterion":"criteria"} = ${n} comparison steps, covering ${2*pairs+unmatched} criteria. Each pair counts as one step; each unmatched criterion also counts as one. Step 0 is the starting point. The horizontal axis follows the selected display order, not time or importance rank. Remaining points = 100 minus accumulated score reductions attributed to that trial. Overall similarity: ${path.endpoint.toFixed(2)} / 100; neither line is a separate trial score.`;
}
let pathView={runId:null,x:0,y:0,zoom:1,svg:null,apply:null},pathDragging=false,pathIgnoreClickUntil=0;
function pathPosition(svg,event){const point=svg.createSVGPoint();point.x=event.clientX;point.y=event.clientY;return point.matrixTransform(svg.getScreenCTM().inverse());}
function changePathZoom(factor,event=null){
  if(!pathView.svg)return;closePathPreview();const old=pathView.zoom,anchor=event?pathPosition(pathView.svg,event):{x:pathView.x+550/old,y:pathView.y+200/old};
  const fx=(anchor.x-pathView.x)*old/1100,fy=(anchor.y-pathView.y)*old/400;pathView.zoom=Math.max(1,Math.min(20,old*factor));pathView.x=anchor.x-fx*1100/pathView.zoom;pathView.y=anchor.y-fy*400/pathView.zoom;pathView.apply?.();
}
function resetPathView(){closePathPreview();pathView.x=0;pathView.y=0;pathView.zoom=1;pathView.apply?.();}
$("criterionPathOrder").addEventListener("change",()=>{if(current){resetPathView();renderCriterionPath();}});
$("criterionPathReset").addEventListener("click",resetPathView);
$("criterionPathPopover").addEventListener("mouseenter",()=>clearTimeout(pathPreviewTimer));
$("criterionPathPopover").addEventListener("mouseleave",schedulePathPreviewClose);

function svgNode(tag,attrs={},text){const element=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [key,value]of Object.entries(attrs))element.setAttribute(key,String(value));if(text!==undefined)element.textContent=text;return element;}
function renderCriterionMap(){
  closePointPreview();$("criterionPointPopover")?.remove();const root=$("criterionMap");root.replaceChildren();$("buildMapButton").hidden=true;
  if(mapView.runId!==current.run_id){mapView={runId:current.run_id,x:0,y:0,zoom:1,svg:null,apply:null,matchedBounds:null};$("mapHighlightMatches").checked=false;}
  const units=current.trial_score.contributions,unitLookup=new Map();for(const u of units)for(const id of u.criterion_ids)unitLookup.set(id,u);
  const rows=[...current.criteria_a.map(r=>({...r,side:"A"})),...current.criteria_b.map(r=>({...r,side:"B"}))].filter(r=>unitLookup.has(r.criterion_id));
  const positions=new Map(),matches=units.filter(u=>u.kind==="matched").sort((a,b)=>a.title.localeCompare(b.title)||a.unit_id.localeCompare(b.unit_id));
  for(const side of ["A","B"]){const unmatched=rows.filter(r=>r.side===side&&unitLookup.get(r.criterion_id).kind!=="matched").sort((a,b)=>a.entity.localeCompare(b.entity)||a.criterion_id.localeCompare(b.criterion_id));unmatched.forEach((r,i)=>{const radius=Math.sqrt((i+.5)/Math.max(1,unmatched.length)),angle=i*Math.PI*(3-Math.sqrt(5));positions.set(r.criterion_id,[(side==="A"?125:515)+Math.cos(angle)*radius*68,185+Math.sin(angle)*radius*112]);});}
  matches.forEach((u,i)=>{const y=80+210*(i+.5)/Math.max(1,matches.length);for(const id of u.criterion_ids){const r=rows.find(r=>r.criterion_id===id);if(r)positions.set(id,[r.side==="A"?228-Math.abs(y-185)*.1:412+Math.abs(y-185)*.1,y]);}});
  const svg=svgNode("svg",{viewBox:"0 0 640 380",tabindex:0,role:"group","aria-label":"Two trial groups connected by paired criteria. Position is for readability, not a measure of clinical similarity."});
  for(const [side,x,color]of [["A",160,"#2475b0"],["B",480,"#c77624"]]){svg.append(svgNode("ellipse",{cx:x,cy:185,rx:137,ry:142,fill:color,"fill-opacity":.055,stroke:color,"stroke-opacity":.22}),svgNode("text",{x,y:24,"text-anchor":"middle",fill:color,"font-size":13,"font-weight":650},`Trial ${side} · ${rows.filter(r=>r.side===side).length} criteria`));}
  const active=units.find(u=>u.unit_id===selectedScoreUnit);
  for(const u of matches){const pair=u.criterion_ids.map(id=>positions.get(id));if(pair.length!==2||pair.some(p=>!p))continue;const [a,b]=pair,line=svgNode("line",{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:u.unit_id===selectedScoreUnit?"#75548a":"#8c9ba8","stroke-opacity":u.unit_id===selectedScoreUnit?1:.5,"stroke-width":u.unit_id===selectedScoreUnit?2.3:1.2,"vector-effect":"non-scaling-stroke",class:"map-match-line"});line.append(svgNode("title",{},`${u.title} · agreement estimate ${u.estimated_agreement.toFixed(2)}${u.uncertain?" (needs review)":""}`));svg.append(line);}
  for(const row of rows){const unit=unitLookup.get(row.criterion_id),position=positions.get(row.criterion_id);if(!position)continue;const point={criterion_id:row.criterion_id,side:row.side},color=row.side==="A"?"#2475b0":"#c77624",selected=active?.criterion_ids.includes(row.criterion_id),radius=selected?7:unit.kind==="matched"?5.5:4;
    const circle=svgNode("circle",{cx:position[0],cy:position[1],r:radius,"data-base-r":radius,"data-kind":unit.kind,fill:color,stroke:unit.kind==="matched"?"white":color,"stroke-width":selected?2.5:1.5,"vector-effect":"non-scaling-stroke",tabindex:0,role:"button",class:`criterion-point trial-${row.side.toLowerCase()}`,"aria-label":`Trial ${row.side}: ${row.entity}. ${row.source}. ${unit.kind}; select to inspect.`,"aria-haspopup":"dialog","aria-controls":"criterionPointPopover","aria-expanded":"false"});
    circle.addEventListener("mouseenter",e=>showPointPreview(point,unit,circle,e));circle.addEventListener("mouseleave",schedulePointPreviewClose);circle.addEventListener("focus",e=>showPointPreview(point,unit,circle,e));circle.addEventListener("blur",e=>{if(!$("criterionPointPopover")?.contains(e.relatedTarget))schedulePointPreviewClose();});circle.addEventListener("click",e=>showPointPreview(point,unit,circle,e));circle.addEventListener("keydown",e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();showPointPreview(point,unit,circle,e);$("criterionPointReview").focus();}if(e.key==="Escape")closePointPreview();});svg.append(circle);
  }
  const matchedPoints=matches.flatMap(u=>u.criterion_ids.map(id=>positions.get(id))).filter(Boolean);mapView.matchedBounds=matchedPoints.length?{xmin:Math.min(...matchedPoints.map(p=>p[0])),xmax:Math.max(...matchedPoints.map(p=>p[0])),ymin:Math.min(...matchedPoints.map(p=>p[1])),ymax:Math.max(...matchedPoints.map(p=>p[1]))}:null;
  $("mapFocusMatches").disabled=!matches.length;$("mapFocusMatches").textContent=`Focus ${matches.length} pairs`;$("mapHighlightMatches").disabled=!matches.length;
  root.append(svg);mapView.svg=svg;mapView.apply=()=>{svg.setAttribute("viewBox",`${mapView.x} ${mapView.y} ${640/mapView.zoom} ${380/mapView.zoom}`);for(const c of svg.querySelectorAll(".criterion-point")){c.setAttribute("r",Number(c.getAttribute("data-base-r"))/mapView.zoom);c.setAttribute("opacity",$("mapHighlightMatches").checked&&c.getAttribute("data-kind")!=="matched"?.2:1);}$("mapZoomLevel").textContent=`${Math.round(mapView.zoom*100)}%`;};installMapNavigation(svg);mapView.apply();
  $("mapDescription").textContent=`${matches.length} identified criterion pairs. Paired criteria face the other trial; other points have no identified match. A link means the requirements are related, not equivalent. A larger dot highlights an explicitly selected review item, not higher importance. Spacing is for layout only.`;
  const preview=node("section",undefined,"point-popover");preview.id="criterionPointPopover";preview.hidden=true;preview.setAttribute("role","dialog");preview.setAttribute("aria-label","Criterion preview");preview.addEventListener("mouseenter",()=>clearTimeout(pointPreviewTimer));preview.addEventListener("mouseleave",schedulePointPreviewClose);preview.addEventListener("focusin",()=>clearTimeout(pointPreviewTimer));preview.addEventListener("focusout",e=>{if(!preview.contains(e.relatedTarget))schedulePointPreviewClose();});document.body.append(preview);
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
  closePathPreview();
  if(mapDragging||Date.now()<mapIgnoreClickUntil)return;
  clearTimeout(pointPreviewTimer);const preview=$("criterionPointPopover"),row=byId(point.criterion_id);if(!preview||!row)return;
  if(pointPreviewAnchor&&pointPreviewAnchor!==anchor)pointPreviewAnchor.setAttribute("aria-expanded","false");pointPreviewAnchor=anchor;anchor.setAttribute("aria-expanded","true");
  preview.replaceChildren();preview.className="point-popover trial-"+point.side.toLowerCase();
  preview.append(node("div",trialCaption(point.side,true),"eyebrow"),node("h3",row.entity),node("p",row.source,"point-preview-text"));
  const severity=unit.importance_values.find(item=>item.criterion_id===point.criterion_id);
  preview.append(node("p",`${unit.kind==="matched"?"Paired criterion":"Criterion without an identified match"} · ${importanceDisplay(severity)}`,"point-preview-summary"));
  const button=node("button","Review / edit criterion","primary");button.id="criterionPointReview";button.type="button";button.addEventListener("click",()=>selectScoreUnit(unit,point.criterion_id));preview.append(button);
  preview.hidden=false;const rect=anchor.getBoundingClientRect(),size=preview.getBoundingClientRect();
  const x=Number.isFinite(event?.clientX)&&event.clientX!==0?event.clientX:rect.right,y=Number.isFinite(event?.clientY)&&event.clientY!==0?event.clientY:rect.top;
  preview.style.left=`${Math.max(12,Math.min(x+12,window.innerWidth-size.width-12))}px`;
  preview.style.top=`${Math.max(document.querySelector("header").getBoundingClientRect().height+12,Math.min(y+12,window.innerHeight-size.height-12))}px`;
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
  root.append(node("p",unit.kind==="unmatched"?`${trialCaption(unitSide(unit),true)} · Criterion without an identified match`:"Paired criteria · Trial A ↔ Trial B","eyebrow"),node("h2",unit.title));
  if(selectedCriterionId&&unit.criterion_ids.includes(selectedCriterionId)){
    const selectedRow=byId(selectedCriterionId),side=current.criteria_a.some(r=>r.criterion_id===selectedCriterionId)?"A":"B";
    root.append(node("p",`Reviewing ${trialCaption(side)} · ${selectedRow.entity}`,"frame"));
  }
  const severity=node("div",undefined,"selected-severity");
  for(const item of unit.importance_values||[]){const entry=node("div",undefined,"trial-key trial-"+(item.side||unitSide(unit)).toLowerCase());entry.append(node("strong",`Trial ${item.side||unitSide(unit)} · Importance score (0–1) ${severityText(item)}`),node("span",importanceRankText(item),"importance-rank"),node("span",`Within-trial weight ${item.within_trial_weight.toFixed(4)} · overall share ${item.comparison_share_percent.toFixed(2)}%`),node("span",severityOrigin(item)),node("p",importanceExplanation(item)));if(item.method?.startsWith("trained_importance_")){const original=node("details");original.append(node("summary","Original model record"),node("p",item.rationale));entry.append(original);}severity.append(entry);}root.append(severity,node("p",comparisonExplanation(unit)));if(unit.method==="assignment_gap"){const original=node("details");original.append(node("summary","Original calculation note"),node("p",unit.reason));root.append(original);}
  const back=node("button","Back to comparison","secondary");back.addEventListener("click",()=>$("runConsole").close());root.append(back);
  for(const id of unit.criterion_ids)root.append(sourceCard(byId(id),current.criteria_a.some(r=>r.criterion_id===id)?"A":"B"));
  if(unit.kind==="unmatched"&&unit.similarity_loss_points!=null){
    root.append(node("h3","How this criterion changes the overall score"),node("p",`Raw importance ${unit.importance_values[0].estimated_importance.toFixed(3)} becomes within-trial weight ${unit.importance_values[0].within_trial_weight.toFixed(4)}. Each trial contributes 50%, so this criterion has ${unit.importance_share_percent.toFixed(2)}% of the overall comparison weight.`),node("p",`Estimated score reduction = 50 × ${unit.importance_values[0].within_trial_weight.toFixed(4)} × (1 − ${unit.estimated_agreement.toFixed(3)}) = ${unit.similarity_loss_points.toFixed(3)} points.`),node("p",`Possible reduction ${unit.minimum_loss_points.toFixed(3)}–${unit.maximum_loss_points.toFixed(3)} points, keeping importance fixed. ${unit.uncertain?"Check the other trial’s source text for a missed requirement before confirming this difference.":"This criterion comparison includes a saved agreement assessment."}`));
  }
  root.append(node("p",`Possible contribution: ${unit.lower_contribution.toFixed(3)} to ${unit.upper_contribution.toFixed(3)} score points under the current unresolved assumptions.`));
  root.append(node("p",`${unit.method==="assignment_gap"?"Assumed agreement for an unpaired criterion":"Agreement"} ${unit.estimated_agreement.toFixed(3)} / 1 · ${unit.mass} ${unit.mass===1?"criterion":"criteria"} · combined normalized weight ${unit.weight.toFixed(4)} · score contribution ${unit.contribution.toFixed(3)} points${unit.uncertain?" (needs review)":""}`));
  if(unit.pair_id){const button=node("button","Read the paired source text and assessment","secondary");button.addEventListener("click",()=>{selected=unit.pair_id;detailKey="";renderRows();renderDetail();$("pairEvidence").open=true;$("pairDetail").scrollIntoView({behavior:"smooth"});});root.append(button);}
  const form=node("form",undefined,"score-review-form");form.append(node("h3","Review how closely the requirements agree"),node("p",unit.kind==="unmatched"?"Read the other trial’s source before confirming that no related requirement was missed. Record 0 for a confirmed unmatched difference. Explain any intermediate value using the source. This form changes agreement; the separate form below changes importance.":"0 means the requirements do not agree; 1 means they state the same eligibility requirement. Use intermediate values only with a source-based clinical explanation. These values are not probabilities. Importance is reviewed separately below."));
  const history=current.score_reviews?.[unit.unit_id]||[],latest=history.at(-1);
  if(unit.review_outdated)form.append(node("p","A later relationship review invalidated the previous numeric score. Review it again.","tag review"));
  const field=(text,input)=>{const label=node("label",text);label.append(input);form.append(label);};
  const value=node("input");value.type="number";value.min="0";value.max="1";value.step="any";value.required=true;value.value=unit.review_outdated?"":latest?.agreement??"";field("Your agreement assessment (0–1)",value);
  const reviewer=node("input");reviewer.required=true;reviewer.value=latest?.reviewer_id||"";field("Reviewer",reviewer);
  const reason=node("textarea");reason.required=true;reason.value=latest?.rationale||"";field("Reason and source evidence",reason);
  const save=node("button","Save score review","primary");save.type="submit";save.disabled=running(current);form.append(save);
  if(history.length)form.append(node("p",`${history.length} saved score review(s); prior versions retained in export.`));
  form.addEventListener("submit",async event=>{event.preventDefault();save.disabled=true;try{setActive(await api(`/api/runs/${current.run_id}/score-review`,{unit_id:unit.unit_id,agreement:Number(value.value),reviewer_id:reviewer.value,rationale:reason.value,expected_revision:current.revision}));notice("Agreement review saved; the overall score has been recalculated.");}catch(error){notice(error.message,true);save.disabled=false;}});
  root.append(form);
  if(current.trial_score.settings.importance!=="equal")for(const importance of unit.importance_values||[])root.append(importanceReviewForm(importance));
}

function importanceReviewForm(item){
  const section=node("section",undefined,"score-review-form");
  section.append(node("h3",`Review Trial ${item.side||""} importance · ${item.entity}`),node("p",`${importanceDisplay(item)} · ${severityOrigin(item)}${item.rank!=null?` · original model-suggested rank ${item.rank}`:""}`));
  section.append(node("p","This edits raw importance; weights within this trial are then normalized again to sum to 1. Importance guide: near 0 = little clinical relevance; around 0.5 = a meaningful secondary requirement; near 1 = central to the population, treatment suitability or safety. This is the project’s research rubric, not a validated risk scale."));
  if(item.quote)section.append(node("blockquote",item.quote));
  const form=node("form");
  const field=(title,input)=>{const label=node("label",title);label.append(input);form.append(label);};
  const value=node("input");value.type="number";value.min="0";value.max="1";value.step="any";value.required=true;value.value=item.importance??"";field("Importance for this trial (0–1)",value);
  const reviewer=node("input");reviewer.required=true;field("Reviewer",reviewer);
  const rationale=node("textarea");rationale.required=true;field("Why this criterion matters for this trial",rationale);
  const save=node("button","Save importance review","primary");save.type="submit";save.disabled=running(current);form.append(save);
  form.addEventListener("submit",async event=>{event.preventDefault();save.disabled=true;try{setActive(await api(`/api/runs/${current.run_id}/importance-review`,{criterion_id:item.criterion_id,importance:Number(value.value),reviewer_id:reviewer.value,rationale:rationale.value,expected_revision:current.revision}));notice("Importance review saved; ranks and the overall score have been updated.");}catch(error){notice(error.message,true);save.disabled=false;}});
  section.append(form);return section;
}

function installPathNavigation(svg){
  const pointers=new Map();let drag=null,pinch=null;
  const begin=()=>{
    const values=[...pointers.values()];
    if(values.length===1){drag={point:values[0],x:pathView.x,y:pathView.y,zoom:pathView.zoom};pinch=null;}
    if(values.length>=2){const [a,b]=values,mid={clientX:(a.clientX+b.clientX)/2,clientY:(a.clientY+b.clientY)/2};pinch={distance:Math.max(1,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)),zoom:pathView.zoom,anchor:pathPosition(svg,mid)};drag=null;pathDragging=true;closePathPreview();}
  };
  svg.addEventListener("wheel",event=>{event.preventDefault();changePathZoom(Math.exp(-event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?300:1)*.006),event);},{passive:false});
  svg.addEventListener("pointerdown",event=>{if(event.pointerType==="mouse"&&event.button!==0)return;pointers.set(event.pointerId,{clientX:event.clientX,clientY:event.clientY});begin();});
  svg.addEventListener("pointermove",event=>{
    if(!pointers.has(event.pointerId))return;pointers.set(event.pointerId,{clientX:event.clientX,clientY:event.clientY});
    if(pointers.size>=2&&pinch){
      event.preventDefault();closePathPreview();const [a,b]=[...pointers.values()],mid={clientX:(a.clientX+b.clientX)/2,clientY:(a.clientY+b.clientY)/2},world=pathPosition(svg,mid);
      const fx=(world.x-pathView.x)*pathView.zoom/1100,fy=(world.y-pathView.y)*pathView.zoom/400;
      pathView.zoom=Math.max(1,Math.min(20,pinch.zoom*Math.pow(Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)/pinch.distance,1.6)));pathView.x=pinch.anchor.x-fx*1100/pathView.zoom;pathView.y=pinch.anchor.y-fy*400/pathView.zoom;pathView.apply?.();return;
    }
    if(!drag)return;const dx=event.clientX-drag.point.clientX,dy=event.clientY-drag.point.clientY;
    if(!pathDragging&&Math.hypot(dx,dy)<4)return;pathDragging=true;closePathPreview();svg.setPointerCapture?.(event.pointerId);svg.classList.add("panning");event.preventDefault();
    const rect=svg.getBoundingClientRect(),worldPerPixel=Math.max(1100/drag.zoom/rect.width,400/drag.zoom/rect.height);pathView.x=drag.x-dx*worldPerPixel;pathView.y=drag.y-dy*worldPerPixel;pathView.apply?.();
  });
  const finish=event=>{if(pathDragging)pathIgnoreClickUntil=Date.now()+300;pointers.delete(event.pointerId);if(svg.hasPointerCapture?.(event.pointerId))svg.releasePointerCapture(event.pointerId);svg.classList.remove("panning");pathDragging=false;if(pointers.size)begin();else{drag=null;pinch=null;}};
  svg.addEventListener("pointerup",finish);svg.addEventListener("pointercancel",finish);
  svg.addEventListener("keydown",event=>{
    if(["+","=","-","_","0","ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(event.key)){
      event.preventDefault();if(["+","="].includes(event.key))changePathZoom(1.7);else if(["-","_"].includes(event.key))changePathZoom(1/1.7);else if(event.key==="0")resetPathView();else{closePathPreview();const d=35/pathView.zoom;if(event.key==="ArrowLeft")pathView.x-=d;if(event.key==="ArrowRight")pathView.x+=d;if(event.key==="ArrowUp")pathView.y-=d;if(event.key==="ArrowDown")pathView.y+=d;pathView.apply?.();}
    }
  });
}

function refineWorkspaceControls(){
  // Keep only one lexical and one clinical retriever in the presentation UI.
  $("retrievalModel").replaceChildren();for(const [id,label]of [["tfidf","Shared-word matching (TF–IDF)"],["biolord","Clinical-language matching (BioLORD)"]]){const option=node("option",label);option.value=id;$("retrievalModel").append(option);}
  $("useTrainedRelationship").closest("label").hidden=true;for(const id of ["bm25K1","bm25B"])$(id).closest("label").hidden=true;
  for(const id of ["settingsJudgeModel","settingsCriticModel"]){const previous=$(id),select=node("select");select.id=id;select.required=true;previous.replaceWith(select);}
  const status=node("p","Checking which online models are available…","provider-catalog-status");status.id="providerModelStatus";$("primaryProviders").after(status);
  const retry=node("button","Refresh available models","secondary");retry.id="refreshProviderModels";retry.type="button";retry.addEventListener("click",refreshProviderModelChoices);status.after(retry);
  document.querySelector("#setupPage .heading-actions").hidden=true;
  const source=node("section",undefined,"setup source-choice");source.innerHTML='<h2>Choose input criteria</h2><label>Source<select id="inputSource"><option value="catalog">Saved 100-trial dataset</option><option value="upload">Upload extracted criteria</option></select></label><p>Use the saved trial dataset or upload a combined workbook or separate trial files.</p>';
  $("uploadPanel").before(source);$("inputSource").addEventListener("change",chooseInputSource);
  const bounds=node("details",undefined,"console-section");bounds.id="scoreBoundsDetails";bounds.innerHTML='<summary>How unresolved items could change the score</summary><div id="scoreBoundsExplanation">Open a comparison to inspect its unresolved inputs.</div>';
  $("consoleBody").prepend(bounds);const explain=node("button","What still needs review?","secondary compact");explain.id="explainScoreBounds";explain.addEventListener("click",()=>{openRunConsole();bounds.open=true;bounds.scrollIntoView({behavior:"smooth",block:"start"});});$("trialScoreRange").after(explain);
  const controls=node("div",undefined,"contribution-scale-controls");controls.innerHTML='<label>Bar range: ± score points<input id="impactRange" type="number" min="0.01" max="50" step="any" value="50" placeholder="50"></label><button id="resetImpactRange" class="secondary">Full scale (0–100)</button><button id="fitImpactRange" class="secondary">Magnify bars</button><p>Default view: −50 to +50 contribution points. Add all contributions to the 50-point reference to obtain the total score. This midpoint is not a clinical cutoff. Magnify bars adapts to this comparison’s largest absolute contribution, rounded up to two significant digits. Filters do not rescale the bars. Changing the view does not change the calculation.</p><p id="impactRangeStatus" aria-live="polite"></p>';
  document.querySelector(".impact-controls").after(controls);$("impactRange").addEventListener("input",()=>current&&renderImpactRows());$("resetImpactRange").addEventListener("click",()=>{$("impactRange").value="50";if(current)renderImpactRows();});$("fitImpactRange").addEventListener("click",()=>{if(current){$("impactRange").value=String(magnifiedBarRange(current.trial_score.contributions));renderImpactRows();}});
  $("unmatchedSummary").hidden=true;$("unmatchedHeading").textContent="Criteria without an identified match: importance and score effect";
  const formula=document.querySelector(".metric-explainer");formula.className="metric-explainer formula-panel";formula.innerHTML='<math display="block" aria-label="Overall importance share in percent equals 50 times criterion importance divided by its own trial importance total"><mrow><mtext>Overall importance share (%)</mtext><mo>=</mo><mn>50</mn><mo>×</mo><mfrac><mtext>Criterion importance</mtext><mtext>Own-trial importance total</mtext></mfrac></mrow></math><math display="block" aria-label="Loss in score points equals importance share in percent times one minus agreement"><mrow><mtext>Score reduction (points)</mtext><mo>=</mo><mtext>Share of total importance (%)</mtext><mo>×</mo><mo>(</mo><mn>1</mn><mo>−</mo><mtext>Agreement</mtext><mo>)</mo></mrow></math><span class="formula-note">Weights sum to 1 within each trial; each trial contributes 50%. By default, a criterion without an identified match receives agreement 0. Its share of importance then equals the number of score points deducted. Open the criterion details to inspect this calculation.</span>';
  const table=$("unmatchedRows").closest("table");table.querySelector("thead").innerHTML='<tr><th>From trial<label><span class="visually-hidden">Filter trial</span><select id="unmatchedTrial"><option value="">Both trials</option><option value="A">Trial A</option><option value="B">Trial B</option></select></label></th><th>Criterion<label><span class="visually-hidden">Filter criterion text</span><input id="unmatchedText" type="search" placeholder="Search criterion"></label></th><th>Importance rank<label><span class="visually-hidden">Order by importance rank within each trial</span><select id="unmatchedRankOrder"><option value="">Default</option><option value="most">Most important first</option><option value="least">Least important first</option></select></label></th><th>Importance score (0–1)<label><span class="visually-hidden">Order by importance</span><select id="unmatchedImportanceOrder"><option value="">Default</option><option value="min">Min first</option><option value="max">Max first</option></select></label></th><th>Overall weight share (%)<label><span class="visually-hidden">Order by weight share</span><select id="unmatchedWeightOrder"><option value="">Default</option><option value="min">Min first</option><option value="max">Max first</option></select></label></th></tr>';
  const rankNote=node("p","Rank 1 is the highest importance. “7 / 44” means rank 7 among 44 assessed criteria in that trial, including paired criteria not shown here. “Proposed” identifies an original suggested rank in a saved comparison; current ranks update after review. Gaps such as 1, 3, 4 are expected when rank 2 is paired or filtered out. Ties share a rank. Ranks use full-precision values, so two rounded scores can look equal but have different ranks. Review edits update ranks. Compare ranks only within the same trial.","rank-explainer");table.parentElement.before(rankNote);
  const filterSummary=node("p",undefined,"filter-summary");filterSummary.id="unmatchedFilterSummary";table.parentElement.before(filterSummary);const reset=node("button","Reset table view","secondary compact");reset.id="resetUnmatchedFilters";filterSummary.before(reset);reset.addEventListener("click",()=>{for(const input of table.querySelectorAll("thead input,thead select"))input.value="";if(current)renderUnmatchedRows();});for(const input of table.querySelectorAll("thead input,thead select"))input.addEventListener("input",()=>{if(input.value&&["unmatchedRankOrder","unmatchedImportanceOrder","unmatchedWeightOrder"].includes(input.id))for(const id of ["unmatchedRankOrder","unmatchedImportanceOrder","unmatchedWeightOrder"])if(id!==input.id)$(id).value="";if(current)renderUnmatchedRows();});
  $("mapHeading").textContent="1. Which requirements have a related criterion in the other trial?";$("mapHeading").nextElementSibling.textContent="Each group contains one trial’s criteria. A line joins a pair of related requirements; it does not mean they are equivalent. Hover to read the text or open a review.";
  document.querySelector("#criteriaPage .map-help").textContent="Scroll/pinch to zoom; drag to pan. Nodes are grouped by trial for readability; spacing does not measure clinical distance.";
  $("impactHeading").nextElementSibling.textContent="Each bar adds or subtracts points from a 50-point starting reference. Right adds; left subtracts. The center means no change, not a total score of zero. Color identifies the trial or a paired comparison.";
}
async function refreshProviderModelChoices(){
  $("refreshProviderModels").disabled=true;$("refreshProviderModels").textContent="Checking model list…";
  try{const catalog=await api("/api/provider-models");setProviderModelChoices(catalog);}
  catch(error){$("providerModelStatus").textContent=error.status===404?"This running server does not have the model-list endpoint. Stop and restart the TriAlign Python server, then refresh this page. The configured model shown here is not a list of everything your key can access.":"The online model list could not be loaded. Showing configured defaults only; this does not establish which models your key can access. Check the server connection and try again.";}
  finally{$("refreshProviderModels").disabled=false;$("refreshProviderModels").textContent="Refresh available models";}
}
function setProviderModelChoices(catalog){
  for(const [id,configured]of [["settingsJudgeModel",health.model],["settingsCriticModel",health.critic_model||health.model]]){const select=$(id),previous=select.value||configured,choices=[...new Set([...(catalog.models||[]),configured,previous])].filter(Boolean).sort();select.replaceChildren();for(const name of choices){const reported=catalog.source==="api"&&catalog.models.includes(name),option=node("option",name+(catalog.source==="api"&&!reported?" · configured here, not confirmed by the service":""));option.value=name;select.append(option);}select.value=previous;}
  $("providerModelStatus").textContent=catalog.pending?"Checking the online service’s model list. Configured model names are available while this completes.":!health.llm_configured?"No online service key is configured. Matching and local importance methods remain available.":catalog.source==="api"?"Models reported by your online AI service. Some listed models may not support the response format needed for this comparison.":"The service could not confirm an available-model list. Showing names from this computer’s configuration; check the service key and model access if assessment fails.";
}
function chooseInputSource(){
  const upload=$("inputSource").value==="upload";
  if(upload){uploaded=null;clearRunView();trialOptions([]);$("uploadPanel").hidden=false;updateInputSummary();}
  else{$("uploadPanel").hidden=true;$("useCatalog").click();}
}
function renderScoreBounds(){
  const score=current.trial_score,root=$("scoreBoundsExplanation");root.replaceChildren();if(score.lower==null||score.upper==null){root.append(node("p","The possible score range is calculated after importance and criterion matching are ready."));return;}
  root.append(node("p",`Possible score under unresolved assumptions: ${score.lower.toFixed(2)}–${score.upper.toFixed(2)} / 100.`));
  const gaps=score.unmatched_summary?.unverified_count||0,pairs=score.contributions.filter(u=>u.kind==="matched"&&u.uncertain).length;
  root.append(node("p",`${gaps} criteria without a confirmed match and ${pairs} pairs with unresolved agreement. To show how much these unknowns matter, the lower calculation gives them agreement 0 and the upper gives them agreement 1, keeping assessed importance fixed. A missing match may be an overlooked requirement, not a true difference.`));
  root.append(node("p",score.unassessed_importance?"Some importance values are missing. The possible range expands to 0–100 until those values are assessed.":"This is a sensitivity range based on alternative assumptions about unresolved items. It is not a statistical confidence interval and does not describe the proportion of patients eligible for both trials."));
}

function renderUnmatchedAccounting(score,summary){
  const root=$("unmatchedAccounting");root.replaceChildren();if(!summary||score.estimate==null)return;
  const fmt=value=>value==null?"—":value.toFixed(2),card=(title,value,note)=>{const c=node("section",undefined,"accounting-card");c.append(node("h4",title),node("strong",value),node("p",note));return c;};
  const comparisons=node("div",undefined,"accounting-comparison");
  comparisons.append(card("Paired criteria only",summary.score_ignoring_unmatched==null?"No identified criterion pairs":`${fmt(summary.score_ignoring_unmatched)} / 100`,"Excludes criteria without a match. The paired subset alone is scored out of 100."),card("All criteria · overall score",`${fmt(score.estimate)} / 100`,"Includes every criterion’s importance, including criteria without a match."));root.append(comparisons);
  const matchedShare=Math.max(0,100-summary.importance_share_percent);root.append(node("p",`Paired criteria account for ${fmt(matchedShare)}% of total importance. The paired subset can agree closely even when most of the trial requirements have no identified match.`,"accounting-context"));
  root.append(node("h4","Where the 100 score points go"));const bar=node("div",undefined,"accounting-stack");bar.setAttribute("role","img");bar.setAttribute("aria-label",`${fmt(score.estimate)} points retained agreement, ${fmt(summary.matched_loss_points)} matched differences, ${fmt(summary.estimated_loss_points)} unmatched penalty.`);
  const legend=node("div",undefined,"accounting-legend");
  for(const [label,value,cls]of [["Points from agreement",score.estimate,"retained"],["Estimated reduction from differences in paired criteria",summary.matched_loss_points,"matched-loss"],["Estimated reduction for criteria without a match",summary.estimated_loss_points,"unmatched-loss"]]){const part=node("span",undefined,cls);part.style.width=`${Math.max(0,value)}%`;part.title=`${label}: ${fmt(value)} points`;bar.append(part);const entry=node("div",undefined,cls);entry.append(node("strong",`${fmt(value)} points`),node("span",label));legend.append(entry);}
  root.append(bar,legend);const equation=node("p",undefined,"accounting-equation");equation.append(node("span","100 ≈ "),node("strong",fmt(score.estimate)),node("span",` from agreement + ${fmt(summary.matched_loss_points)} from paired differences + ${fmt(summary.estimated_loss_points)} from criteria without a match`));root.append(equation,node("p","Display values are rounded; calculations use full precision.","cell-note"));
  const origins=node("div",undefined,"unmatched-origins");for(const side of ["A","B"]){const info=summary.trials[side],entry=node("section",undefined,"trial-"+side.toLowerCase());entry.append(node("strong",trialCaption(side)),node("p",`${info.count} criteria without a match · ${fmt(info.importance_share_percent)}% of total importance`));origins.append(entry);}root.append(origins);
  root.append(node("p",summary.unverified_count?`${summary.unverified_count} criteria have no confirmed match. Check the other trial’s source for requirements the matching step may have missed. Until then, these score deductions remain preliminary.`:"The agreement values for these unpaired criteria include saved reviews.","accounting-caution"));
  if(summary.unassessed_severity_count)root.append(node("p",`${summary.unassessed_severity_count} importance values are missing; their calculations use raw importance 1 before within-trial normalization.`,"data-warning"));
}

function addScoreReadingGuide(){
  const intro=node("p","The 0–100 score averages the two trial-side agreement scores equally. Within each trial, importance weights sum to 1. It is not a percentage of patients eligible for both trials, a probability, or a measure of trial quality.","score-reading-note");intro.id="scoreInterpretation";$("trialScoreRange").before(intro);
  const guide=node("details",undefined,"console-section score-guide");guide.id="scoreReadingGuide";guide.innerHTML='<summary>How to read the scores and comparison terms</summary><dl><dt>Criterion</dt><dd>One extracted eligibility requirement. Check the original paragraph when its wording or scope is unclear.</dd><dt>Paired criteria</dt><dd>Two requirements identified as related across the trials. A pair can still differ in thresholds, timing, exceptions or meaning.</dd><dt>Matching score</dt><dd>A text-based measure used to choose possible criterion pairs. It is separate from clinical agreement, and values from different matching methods are not directly interchangeable.</dd><dt>Agreement, 0–1</dt><dd>How closely the requirements align: 1 means the same operational requirement; 0 means they do not agree. Intermediate values need a defensible explanation. This is not the probability that a patient is eligible.</dd><dt>Importance, 0–1</dt><dd>The criterion’s influence under this project’s research rubric. Values near 1 indicate central population, treatment-suitability or safety requirements. This is not a patient-risk probability or a validated severity scale.</dd><dt>Within-trial rank</dt><dd>Rank 1 is the highest current importance among assessed criteria in that trial. Ties share a rank. Ranks do not provide an absolute comparison between trials.</dd><dt>Share of total importance</dt><dd>First divide importance by the total importance in its own trial. Those within-trial weights sum to 1. Each trial contributes half the comparison, so overall share (%) = 50 × within-trial weight.</dd><dt>Contribution, in score points</dt><dd>An addition or deduction from the 50-point reference. Add every contribution to 50 to recover the overall score. The reference is an accounting choice, not a validated clinical cutoff or a patient-based effect estimate.</dd><dt>No identified match</dt><dd>The matching step did not assign a related requirement. The other trial may still contain one. Confirm against its source before treating the gap as a true difference.</dd><dt>Possible score range</dt><dd>The range obtained by varying assumptions for unresolved items. It is not a statistical confidence interval or a patient-eligibility estimate.</dd><dt>Computer checks versus clinical review</dt><dd>Passing a numerical or AI evidence check does not mean a clinician approved the result. Two AI assessments can share model errors, even when they use separate requests.</dd></dl>';
  $("consoleBody").prepend(guide);
  const checkHelp=node("p","AI proposes agreement. A second AI assessment reads the source without seeing the first answer, then checks the evidence. Both steps may use the same model. Review their explanations before recording your own decision.","method-reading-note");$("providerHint").after(checkHelp);
  const localHelp=node("p","With online AI off, matching and local importance still run when configured. Supported numerical comparisons are assessed; contextual cases remain for review.","method-reading-note");document.querySelector(".setup-bottom").after(localHelp);
  const credential=$("settingsCredentialStatus");if(credential.tagName!=="SPAN"){const text=node("span",credential.textContent);text.id=credential.id;credential.replaceWith(text);}
}

function comparisonExplanation(unit){return unit.method==="assignment_gap"?"No related requirement was identified in the other trial. The current calculation applies the chosen deduction, but this may be a missed match. Check the other trial’s source before confirming a genuine difference.":unit.reason;}

function magnifiedBarRange(contributions){const largest=Math.max(.01,...contributions.map(u=>Math.abs(u.contribution))),factor=10**(1-Math.floor(Math.log10(largest)));return Math.min(50,Number((Math.ceil(largest*factor)/factor).toPrecision(12)));}

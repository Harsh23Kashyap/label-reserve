import {evidenceHash} from './integrity.js';
const $=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
const names={ce:'Noisy CE',gce:'Noisy GCE',truncated:'Ordinary truncation',reserved:'Reserved truncation',clean_reference_ce:'Clean-reference CE'};
let data,view='true',undo=null,timer=null,animationFrame=null;
const tabNotes=new Map();
const pct=n=>(100*n).toFixed(1)+'%';
function svg(tag,attrs,text){const e=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e;}
function option(value,text){const o=document.createElement('option');o.value=value;o.textContent=text;return o;}
function selected(){return data.pruning_events.find(e=>e.seed===+$('seed').value&&e.arm===$('arm').value&&e.epoch===+$('epoch').value);}
function key(){return['label-reserve-v1',$('seed').value,$('arm').value,$('epoch').value,$('class').value,view].join(':');}
function readNote(){
 const selectedKey=key();let entry=tabNotes.get(selectedKey);
 if(!entry){try{entry={value:localStorage.getItem(selectedKey)||'',persisted:true};}catch{entry={value:'',persisted:false};}tabNotes.set(selectedKey,entry);}
 $('note').value=entry.value;
 $('note-status').textContent=entry.persisted?(entry.value?'Saved in this browser for this selection.':'No saved note for this selection.'):'Kept in this tab only. Export the evidence to keep a copy.';
}
function saveNote(){
 const entry={value:$('note').value,persisted:false};tabNotes.set(key(),entry);
 try{localStorage.setItem(key(),entry.value);entry.persisted=true;$('note-status').textContent='Saved in this browser for this selection.';}
 catch{$('note-status').textContent='Kept in this tab only. Browser storage refused the save; export to keep a copy.';}
}
function stop(){
 clearTimeout(timer);timer=null;if(animationFrame!==null)cancelAnimationFrame(animationFrame);animationFrame=null;
 $('replay').textContent='Replay retained share';$('kept-fill').style.transition='none';
 if(data){const e=selected();if(e){const c=+$('class').value,share=e['by_'+view][c]/e['total_by_'+view][c];$('kept-fill').setAttribute('height',310*share);$('kept-fill').setAttribute('y',310*(1-share));}}
}
function drawInterval(){
 const s=$('interval'),narrow=s.getBoundingClientRect().width<600,width=narrow?360:800,left=narrow?35:90,span=narrow?300:650,x=v=>left+(v+5)/25*span;
 s.setAttribute('viewBox',`0 0 ${width} 150`);s.replaceChildren();s.append(svg('line',{x1:left,y1:95,x2:left+span,y2:95,stroke:'#8b7e85'}));
 for(const n of [-5,0,5,10,15,20])s.append(svg('text',{x:x(n),y:130,'text-anchor':'middle','font-size':16},n+' pp'));
 s.append(svg('line',{'data-role':'zero',x1:x(0),y1:10,x2:x(0),y2:105,stroke:'#8b7e85','stroke-dasharray':'4 4'}),svg('line',{'data-role':'interval',x1:x(data.primary.t95[0]*100),y1:44,x2:x(data.primary.t95[1]*100),y2:44,stroke:'#9a452e','stroke-width':5}),svg('circle',{'data-role':'mean',cx:x(data.primary.mean*100),cy:44,r:8,fill:'#9a452e'}));
 for(const d of data.primary.paired_differences)s.append(svg('circle',{cx:x(d*100),cy:80,r:5,fill:'#23665e'}));
}
function matrix(){const r=data.runs.find(r=>r.seed===+$('seed').value&&r.arm===$('matrix-arm').value),table=$('matrix');table.replaceChildren();const cap=document.createElement('caption');cap.textContent='True class (rows) by predicted class (columns), 1,000 test records per true class';table.append(cap);const head=document.createElement('tr');for(const text of ['Class',...data.classes]){const th=document.createElement('th');th.textContent=text;th.scope='col';head.append(th);}table.append(head);r.confusion.forEach((row,i)=>{const tr=document.createElement('tr');const th=document.createElement('th');th.scope='row';th.textContent=data.classes[i];tr.append(th);for(const n of row){const td=document.createElement('td');td.textContent=n;tr.append(td);}table.append(tr);});}
function curves(){
 const run=data.runs.find(r=>r.seed===+$('seed').value&&r.arm===$('arm').value),s=$('curves'),narrow=(s.getBoundingClientRect().width||$('workspace').getBoundingClientRect().width)<600,width=narrow?360:800,left=narrow?60:65,right=narrow?345:770,base=narrow?230:220,height=narrow?170:190;
 s.setAttribute('viewBox',narrow?'0 0 360 280':'0 0 800 260');s.replaceChildren();
 for(const n of [0,.5,1])s.append(svg('line',{x1:left,y1:base-n*height,x2:right,y2:base-n*height,stroke:'#d5cbc9'}),svg('text',{x:left-10,y:base+5-n*height,'text-anchor':'end','font-size':narrow?15:13},`${Math.round(n*100)}%`));
 for(const [field,color]of [['train_accuracy_observed','#9a452e'],['validation_accuracy_observed','#23665e']]){const line=svg('polyline',{'data-field':field,points:run.epochs.map(e=>(left+(e.epoch-1)/119*(right-left))+','+(base-e[field]*height)).join(' '),fill:'none',stroke:color,'stroke-width':2});if(field==='validation_accuracy_observed')line.setAttribute('stroke-dasharray','5 4');s.append(line);}
 s.append(svg('text',{x:left,y:narrow?270:250,'font-size':14},'Epoch 1'),svg('text',{x:right,y:narrow?270:250,'text-anchor':'end','font-size':14},'Epoch 120'));
 if(narrow)s.append(svg('text',{x:35,y:16,'font-size':14},'Solid: training'),svg('text',{x:35,y:36,'font-size':14},'Dashed: validation (observed labels)'));
 else s.append(svg('text',{x:left,y:16,'font-size':13},'Solid: training · Dashed: validation (observed labels)'));
 $('epoch-values').replaceChildren(...run.epochs.map(e=>{const tr=document.createElement('tr');for(const v of [e.epoch,pct(e.train_accuracy_observed),pct(e.validation_accuracy_observed),e.retained]){const td=document.createElement('td');td.textContent=v;tr.append(td);}return tr;}));
}
function render(){stop();const e=selected();if(!e)throw Error('No saved pruning event matches these controls.');const c=+$('class').value,n=e['by_'+view][c],total=e['total_by_'+view][c],share=n/total;document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===view)));$('selection').textContent=`${e.seed} · epoch ${e.epoch} · ${data.classes[c]}`;$('retained').textContent=pct(share);$('retention-detail').textContent=`${n.toLocaleString()} / ${total.toLocaleString()} ${view==='true'?'true-class records':'observed-label records'} retained`;$('kept-fill').setAttribute('y',310*(1-share));$('kept-fill').setAttribute('height',310*share);$('garment').setAttribute('aria-label',`${pct(share)} of selected ${view} class retained, ${n} of ${total}.`);$('interpretation').textContent=view==='true'?'True classes are available only for this benchmark audit; the selector did not use them.':'The reserve applies to observed labels. Mislabeled records can enter the same label group.';$('noise').textContent=`Whole training set: ${e.retained_clean.toLocaleString()} clean-label and ${e.retained_noisy.toLocaleString()} corrupted-label records retained. These counts are not restricted to the selected class.`;$('recall-caption').textContent=`${data.classes[c]} recall on clean test labels · seed ${e.seed}`;$('recall-bars').replaceChildren(...data.arms.map(arm=>{const run=data.runs.find(r=>r.seed===e.seed&&r.arm===arm),row=document.createElement('div');row.className='recall-row';row.dataset.arm=arm;const label=document.createElement('span');label.textContent=names[arm];const track=document.createElement('div');track.className='bar-track';const fill=document.createElement('div');fill.className='bar-fill';fill.style.width=run.class_recall[c]*100+'%';track.append(fill);const count=document.createElement('strong');count.textContent=pct(run.class_recall[c]);row.append(label,track,count);return row;}));readNote();matrix();curves();}
function download(ext,value,type){const u=URL.createObjectURL(new Blob([value],{type})),a=document.createElement('a');a.href=u;a.download=`label-reserve-${$('seed').value}-${$('arm').value}-${$('epoch').value}.${ext}`;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),30000);$('export-status').textContent='Download requested. The file contains saved evidence and limitations.';}
function payload(){return{pruning_event:selected(),class_index:+$('class').value,class_name:data.classes[+$('class').value],count_view:view,final_controls:data.runs.filter(r=>r.seed===+$('seed').value).map(({epochs,...r})=>r),primary:data.primary,review_note:$('note').value,limits:data.limits,analysis_sha256:data.evidence_sha256,source:'Zhang and Sabuncu, NeurIPS2018; independently authored benchmark extension'};}
function fail(e){$('workspace').hidden=true;$('retry').hidden=false;$('status').textContent=e.message+' Retry before reviewing or exporting.';}
async function load(){try{$('retry').hidden=true;$('status').textContent='Loading saved evidence…';const response=await fetch('evidence.json',{cache:'no-store'});if(!response.ok)throw Error('Evidence download returned '+response.status);const bytes=await response.arrayBuffer(),hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(n=>n.toString(16).padStart(2,'0')).join('');if(hash!==evidenceHash)throw Error('Evidence integrity check failed.');data=JSON.parse(new TextDecoder().decode(bytes));if(data.runs.length!==15||data.pruning_events.length!==48)throw Error('Saved study inventory is incomplete.');$('seed').replaceChildren(...data.seeds.map(s=>option(s,s)));$('epoch').replaceChildren(...[41,51,61,71,81,91,101,111].map(e=>option(e,e)));$('class').replaceChildren(...data.classes.map((c,i)=>option(i,c)));$('class').value='6';$('matrix-arm').replaceChildren(...data.arms.map(a=>option(a,names[a])));$('matrix-arm').value='truncated';$('limits').replaceChildren(...data.limits.map(t=>{const li=document.createElement('li');li.textContent=t;return li;}));$('provenance').textContent='Saved analysis SHA-256 '+data.evidence_sha256;drawInterval();render();$('workspace').hidden=false;$('status').textContent='15 runs · 1,800 epoch records · 48 pruning events. Saved evidence verified.';}catch(e){fail(e);}}
for(const id of ['seed','arm','epoch','class'])$(id).onchange=()=>{try{render();}catch(e){fail(e);}};$('matrix-arm').onchange=matrix;document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{view=b.dataset.view;render();});$('note').oninput=saveNote;$('clear').onclick=()=>{
 undo={key:key(),value:$('note').value,label:`seed ${$('seed').value}, ${names[$('arm').value]}, epoch ${$('epoch').value}, ${data.classes[+$('class').value]}, ${view} count`};
 const entry={value:'',persisted:false};tabNotes.set(undo.key,entry);$('note').value='';
 try{localStorage.removeItem(undo.key);entry.persisted=true;$('note-status').textContent='Note cleared from this browser for this selection.';}
 catch{$('note-status').textContent='Cleared in this tab only. Browser storage refused the clear; Undo can restore this edit.';}
 $('undo').hidden=false;$('undo').setAttribute('aria-label','Undo note clear for '+undo.label);
};
$('undo').onclick=()=>{
 if(!undo)return;const target=undo,entry={value:target.value,persisted:false};tabNotes.set(target.key,entry);
 try{localStorage.setItem(target.key,target.value);entry.persisted=true;}catch{}
 if(key()===target.key)$('note').value=target.value;
 $('note-status').textContent=(key()===target.key?'Note restored':'Note restored for '+target.label)+(entry.persisted?' in this browser.':' in this tab only.');
 undo=null;$('undo').hidden=true;
};
$('record').onclick=()=>download('json',JSON.stringify(payload(),null,2)+'\n','application/json');$('memo').onclick=()=>{const p=payload();download('md',['# Label Reserve review','',`Seed: ${p.pruning_event.seed}`,`Arm: ${names[p.pruning_event.arm]}`,`Pruning epoch: ${p.pruning_event.epoch}`,`Class: ${p.class_name}; count view: ${view}`,$('retention-detail').textContent,'',p.review_note||'(No note.)','','## Final clean-test recall controls',...p.final_controls.map(r=>`- ${names[r.arm]}: ${pct(r.class_recall[p.class_index])}`),'','## Limits',...p.limits.map(t=>'- '+t),'',`Analysis SHA-256: ${p.analysis_sha256}`,''].join('\n'),'text/markdown');};$('replay').onclick=()=>{
 if(timer!==null||animationFrame!==null){stop();return;}stop();if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 const e=selected(),c=+$('class').value,share=e['by_'+view][c]/e['total_by_'+view][c];
 $('garment').scrollIntoView({block:'center',behavior:'instant'});$('kept-fill').setAttribute('height',0);$('kept-fill').setAttribute('y',310);void $('kept-fill').getBoundingClientRect();$('kept-fill').style.transition='height .9s ease,y .9s ease';$('replay').textContent='Stop replay';
 animationFrame=requestAnimationFrame(()=>{animationFrame=null;$('kept-fill').setAttribute('height',310*share);$('kept-fill').setAttribute('y',310*(1-share));timer=setTimeout(stop,1000);});
};
document.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',()=>{if(d.open&&data){drawInterval();curves();}}));
$('note').addEventListener('focus',stop);matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change',stop);
const plotWidths=new Map();new ResizeObserver(entries=>{let changed=false;for(const e of entries){if(plotWidths.get(e.target)!==e.contentRect.width){plotWidths.set(e.target,e.contentRect.width);changed=true;}}if(changed&&data){drawInterval();curves();}}).observe(document.querySelector('.opening'));
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)stop();},{threshold:.05}).observe($('garment'));$('retry').onclick=load;load();

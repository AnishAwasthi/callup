/* Model search, not a causal baseball experiment.
   node scripts/search_manager_strategies.mjs [model.json] [output.json]
   Separate random-seed blocks for search, candidate selection and final reporting.
*/
import fs from 'node:fs';import {createHash} from 'node:crypto';import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),S=require('../hitter_simulation.js');
const data=JSON.parse(fs.readFileSync(process.argv[2]||'data/processed/team-simulator.json','utf8'));
const modelHash=createHash('sha256').update(fs.readFileSync(process.argv[2]||'data/processed/team-simulator.json')).digest('hex'),engineHash=createHash('sha256').update(fs.readFileSync(new URL('../hitter_simulation.js',import.meta.url))).digest('hex');
const output=process.argv[3]||'data/processed/manager-strategy-search.json';
const starters=data.pitchers.filter(p=>p.role!=='bullpen'),ids=S.presets.map(p=>p.id),clone=x=>JSON.parse(JSON.stringify(x));
const normal=()=>Object.fromEntries(data.lineup.map(h=>[h.id,S.defaultSchedule()]));
const seedBlock=(start,n)=>Array.from({length:n},(_,i)=>start+i),train=seedBlock(1,96),validation=seedBlock(10001,192),test=seedBlock(20001,512);
function run(plans,seeds,{policy='balanced',modelOptions={}}={}){
 const scores=[];let exhausted=0,pitches=0,pa=0,walks=0,changes=0;
 for(const seed of seeds)for(const p of starters){const g=S.simulate(data,{pitcherId:p.id,tendencies:plans,innings:9,seed,bullpenPolicy:policy,modelOptions});scores.push(g.runs);exhausted+=g.bullpenExhausted;changes+=g.pitchingChanges.length;
 for(const r of g.records){pa++;pitches+=r.pitches.length;walks+=r.terminal==='walk';}}
 return {scores,mean:scores.reduce((a,b)=>a+b,0)/scores.length,simulations:scores.length,exhaustionRate:exhausted/scores.length,pitchingChanges:changes/scores.length,pitchesPerPA:pitches/pa,walkRate:walks/pa};
}
function clusters(scores){return Array.from({length:scores.length/starters.length},(_,i)=>scores.slice(i*starters.length,(i+1)*starters.length).reduce((a,b)=>a+b,0)/starters.length);}
function summary(a){const {scores,...rest}=a;return {...rest,interval:{...S.expectation(clusters(scores)),seed_clusters:scores.length/starters.length,games:scores.length}};}
function paired(a,b){const d=a.scores.map((v,i)=>v-b.scores[i]),values=clusters(d),mean=values.reduce((a,b)=>a+b,0)/values.length,variance=values.reduce((s,x)=>s+(x-mean)**2,0)/(values.length-1),se=Math.sqrt(variance/values.length);return {mean,lower:mean-1.96*se,upper:mean+1.96*se,n:values.length,games:d.length,method:'Paired seed-cluster interval across the three starters'};}
const cache=new Map();function fitness(plan){const key=JSON.stringify(plan);if(!cache.has(key))cache.set(key,run(plan,train).mean);return cache.get(key);}
const previous=process.argv.includes('--rescore')?JSON.parse(fs.readFileSync(output,'utf8')):null;
let uniform=[],personal,schedule;
if(!previous){
console.error('Searching eight uniform plans...');
uniform=[];for(const id of ids){const plan=normal();for(const h of data.lineup)plan[h.id].defaultPreset=id;uniform.push({id,plan,mean:fitness(plan)});}
uniform.sort((a,b)=>b.mean-a.mean);
personal=clone(uniform[0].plan);
console.error('Searching per-hitter defaults...');
for(const h of data.lineup){let best=fitness(personal),winner=personal[h.id].defaultPreset;for(const id of ids){const c=clone(personal);c[h.id].defaultPreset=id;const value=fitness(c);if(value>best){best=value;winner=id;}}personal[h.id].defaultPreset=winner;console.error(h.name+': '+winner);}
schedule=clone(personal);
for(let pass=0;pass<2;pass++){let changed=0;console.error('Searching per-appearance schedules, pass '+(pass+1));for(const h of data.lineup)for(const slot of ['1','2','3','4plus']){let best=fitness(schedule),winner=schedule[h.id].byPA[slot]||schedule[h.id].defaultPreset;const previous=winner;
 for(const id of ids){const c=clone(schedule);if(id===c[h.id].defaultPreset)delete c[h.id].byPA[slot];else c[h.id].byPA[slot]=id;const value=fitness(c);if(value>best){best=value;winner=id;}}
 if(winner===schedule[h.id].defaultPreset)delete schedule[h.id].byPA[slot];else schedule[h.id].byPA[slot]=winner;if(winner!==previous)changed++;}console.error('Changed slots: '+changed);if(!changed)break;}
}else{
 if(previous.model_sha256!==modelHash||previous.engine_sha256!==engineHash)throw new Error('Cannot rescore a plan against different model/engine inputs.');
 uniform=previous.uniform_search.map(row=>{const plan=normal();for(const h of data.lineup)plan[h.id].defaultPreset=row.id;return {...row,plan};});
 personal=previous.final.find(c=>c.id==='per_hitter').plan;
 schedule=previous.final.find(c=>c.id==='per_appearance').plan;
}
const candidates=[{id:'normal',plan:normal()},{id:'best_uniform',plan:uniform[0].plan},{id:'per_hitter',plan:personal},{id:'per_appearance',plan:schedule}];
console.error('Selecting candidate on a separate validation seed block...');
const validations=candidates.map(c=>({...c,result:run(c.plan,validation)}));validations.sort((a,b)=>b.result.mean-a.result.mean);const selected=validations[0];
console.error('Frozen candidate: '+selected.id+'; final independent seed evaluation...');
const final=candidates.map(c=>({...c,result:run(c.plan,test)})),base=final.find(c=>c.id==='normal').result,winner=final.find(c=>c.id===selected.id);
const variants=[{id:'balanced',options:{}},{id:'quick_hook',options:{policy:'early'}},{id:'longer_leash',options:{policy:'long'}},{id:'no_bullpen',options:{policy:'off'}},{id:'half_preset_effect',options:{modelOptions:{presetStrength:.5}}},{id:'stronger_preset_effect',options:{modelOptions:{presetStrength:1.5}}},{id:'geometric_calls',options:{modelOptions:{calledStrikes:false}}},{id:'no_family_recognition',options:{modelOptions:{familyRecognition:0}}},{id:'half_family_recognition',options:{modelOptions:{familyRecognition:.5}}},{id:'no_hunt_location_bonus',options:{modelOptions:{huntLocation:false}}},{id:'experimental_count_contact',options:{modelOptions:{countOutcomes:true}}}];
console.error('Testing manager and modeling sensitivity...');
const sensitivity=variants.map(v=>{const a=run(winner.plan,test,v.options),b=run(normal(),test,v.options);return {id:v.id,selected:summary(a),normal:summary(b),difference:paired(a,b)};});
console.error('Testing each hitter contribution by reverting only that hitter...');
const hitters=data.lineup.map(h=>{const c=clone(winner.plan);c[h.id]=S.defaultSchedule();const ablated=run(c,test);return {id:h.id,name:h.name,plan:winner.plan[h.id],marginal_difference:paired(winner.result,ablated),history_vs_R:data.swing_behavior.summaries[`${h.id}|R`],history_vs_L:data.swing_behavior.summaries[`${h.id}|L`]};});
const result={model_sha256:modelHash,engine_sha256:engineHash,objective:'Expected runs across nine offensive innings; equal mixture of three starting pitchers with balanced seven-pitcher bullpen',cutoff:data.model.cutoff,
 methodology:{train_seeds:[1,96],selection_seeds:[10001,10192],final_test_seeds:[20001,20512],search:'Uniform preset screen, one pass per-hitter coordinate search, two passes over 36 appearance slots; local stochastic search, not guaranteed global optimum',candidates_evaluated:previous?.methodology.candidates_evaluated??cache.size,independence:'Seed holdouts test Monte Carlo search overfitting, not generalization to new real MLB games',selected_before_final_test:selected.id},
 uniform_search:uniform.map(({id,mean})=>({id,mean})),validation:validations.map(c=>({id:c.id,...summary(c.result)})),final:final.map(c=>({id:c.id,plan:c.plan,...summary(c.result),difference_from_normal:paired(c.result,base),difference_from_uniform:paired(c.result,final.find(x=>x.id==='best_uniform').result)})),selected_plan:winner.plan,hitters,sensitivity,
 limitations:['Preset multipliers are unmeasured interventions; no causal strategy claims.','No full opposing offense, score leverage, roster availability or learned fatigue model.','Opponent reacts to workload and runs via explicit heuristics, not a trained manager.','Same fixed advancement and one-out simplifications remain.','Intervals quantify simulation noise only; sensitivity is not a substitute for data/model uncertainty.']};
fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n');console.error('Saved '+output);console.log(JSON.stringify({selected:selected.id,final:result.final.map(c=>({id:c.id,mean:c.mean,delta:c.difference_from_normal})),sensitivity:result.sensitivity.map(c=>({id:c.id,delta:c.difference}))},null,2));

import {test} from 'node:test';import assert from 'node:assert/strict';import {createRequire} from 'node:module';
const S=createRequire(import.meta.url)('../hitter_simulation.js');
test('walks force only the necessary runners and a loaded walk scores one',()=>{
 assert.deepEqual(S.advanceBases([null,2,3],'walk',4),{bases:[4,2,3],scored:[],outs:0});
 assert.deepEqual(S.advanceBases([1,null,3],'walk',4),{bases:[4,1,3],scored:[],outs:0});
 assert.deepEqual(S.advanceBases([1,2,3],'walk',4),{bases:[4,1,2],scored:[3],outs:0});
});
test('fixed advancement scores the correct runners without duplicates',()=>{
 assert.deepEqual(S.advanceBases([1,2,3],'single',4),{bases:[4,1,2],scored:[3],outs:0});
 assert.deepEqual(S.advanceBases([1,2,3],'double',4),{bases:[null,4,1],scored:[2,3],outs:0});
 assert.deepEqual(S.advanceBases([1,2,3],'triple',4),{bases:[null,null,4],scored:[1,2,3],outs:0});
 assert.deepEqual(S.advanceBases([1,2,3],'home_run',4),{bases:[null,null,null],scored:[1,2,3,4],outs:0});
 for(let mask=0;mask<8;mask++)for(const result of ['walk','single','double','triple','home_run']){
  const bases=[0,1,2].map(i=>mask&(1<<i)?i+1:null),r=S.advanceBases(bases,result,4);
  assert.equal(r.bases.filter(x=>x!==null).length+r.scored.length,bases.filter(x=>x!==null).length+1);
 }
});
test('third out clears bases and the selected final inning ends the simulation',()=>{
 const g={innings:2,inning:1,inningOuts:2,bases:[1,2,null],runs:0,runsByInning:[0,0],leftOnBase:0,gameFinished:false};
 S.applyTerminal(g,'strikeout',3);assert.equal(g.inning,2);assert.equal(g.inningOuts,0);assert.equal(g.leftOnBase,2);assert.deepEqual(g.bases,[null,null,null]);
 g.inningOuts=2;S.applyTerminal(g,'in_play_out',4);assert.equal(g.gameFinished,true);assert.equal(g.inningOuts,3);
});
test('normal two-strike foul stays alive; foul tip and fourth ball terminate',()=>{
 assert.equal(S.transition({balls:1,strikes:2},'foul').terminal,null);
 assert.equal(S.transition({balls:1,strikes:2},'foul').strikes,2);
 assert.equal(S.transition({balls:1,strikes:2},'foul_tip').terminal,'strikeout');
 assert.equal(S.transition({balls:3,strikes:2},'ball').terminal,'walk');
});
function data(){const d={pitchers:[{id:1,hand:'R'}],lineup:[{id:2,name:'A',side:'R'},{id:3,name:'B',side:'R'},{id:4,name:'C',side:'R'}],families:['Fastball'],contexts:{},locations:{'1|R|Fastball':[[0,.5,95,'FF','heart']]},matchups:{},outcomes:['in_play_out']};
 for(let b=0;b<4;b++)for(let s=0;s<3;s++)for(const prev of ['none','Fastball'])d.contexts[`1|R|${b}|${s}|${prev}`]={probabilities:{Fastball:1}};
 for(const h of d.lineup)d.matchups[`1|${h.id}|Fastball|heart`]={probabilities:[1]};return d;}
test('complete offensive innings follow lineup order and are seed-repeatable',()=>{
 const d=data(),t={2:'take',3:'take',4:'take'},a=S.simulate(d,{pitcherId:1,tendencies:t,innings:9,seed:2});
 assert.equal(a.records.length,27);assert.equal(a.records.reduce((n,r)=>n+r.pitches.length,0),81);assert.equal(a.runs,0);assert.equal(a.gameFinished,true);
 assert.deepEqual(a.records.slice(0,4).map(r=>r.hitterId),[2,3,4,2]);
 assert.deepEqual(a,S.simulate(d,{pitcherId:1,tendencies:t,innings:9,seed:2}));
});
test('run expectancy summary distinguishes a Monte Carlo mean from a single score',()=>{
 const e=S.expectation([0,2,4]);assert.equal(e.mean,2);assert.equal(e.simulations,3);assert.ok(e.lower<=2&&e.upper>=2);
 assert.equal(S.expectation([]),null);
});
test('probability gates use pre-pitch information and count overrides',()=>{
 const d=data(),p=d.pitchers[0],h=d.lineup[0],count={balls:0,strikes:0,previous:null};
 d.locations['1|R|Fastball'].push([2,.5,95,'FF','outside']);
 assert.equal(S.forecastBeforePitch(d,p,h,count).strike,.5);
 assert.equal(S.chooseAction(d,p,h,count,0,{minStrike:.6}).action,'take');
 assert.equal(S.chooseAction(d,p,h,count,0,{target:'Fastball',minFamily:1}).action,'Fastball');
 assert.equal(S.chooseAction(d,p,h,count,0,{target:'Offspeed',minFamily:.5,fallback:'take'}).action,'take');
 assert.equal(S.chooseAction(d,p,h,count,0,{takeFirst:true}).action,'take');
 assert.equal(S.chooseAction(d,p,h,{...count,strikes:2},0,{takeFirst:true,minStrike:1}).action,'swing');
 assert.equal(S.chooseAction(d,p,h,count,0,{base:{target:'any'},byCount:{'0-0':{takeFirst:true}}}).action,'take');
 // With no pitch outcome data at all the decision is still available.
 delete d.matchups;delete d.outcomes;
 assert.equal(S.chooseAction(d,p,h,count,2,{seePitches:3}).action,'take');
});
test('waiting changes actual pitches per PA without inventing an outcome bonus',()=>{
 const d=data(),balanced=S.simulate(d,{pitcherId:1,tendencies:{},innings:1,seed:7});
 const wait=Object.fromEntries(d.lineup.map(h=>[h.id,{takeFirst:true}]));
 const patient=S.simulate(d,{pitcherId:1,tendencies:wait,innings:1,seed:7});
 assert.equal(balanced.records.reduce((n,r)=>n+r.pitches.length,0),3);
 assert.equal(patient.records.reduce((n,r)=>n+r.pitches.length,0),6);
 assert.equal(patient.runs,balanced.runs);
});
function behaviorData(){const d=data();d.swing_behavior={profiles:{}};for(const h of d.lineup)for(let b=0;b<4;b++)for(let s=0;s<3;s++)for(const f of ['Fastball','Breaking ball'])for(const zone of ['heart','edge','outside'])d.swing_behavior.profiles[`${h.id}|R|${b}|${s}|${f}|${zone}`]={probability:zone==='outside'?.25:.65,pitches:20};return d;}
test('presets adjust observed swing odds without perfect zone recognition or contact bonuses',()=>{
 const d=behaviorData(),p=d.pitchers[0],h=d.lineup[0],count={balls:0,strikes:0,previous:null};
 const decision=id=>S.chooseAction(d,p,h,count,0,{preset:id});
 const rate=(id,family,zone)=>S.swingProbability(d,p,h,count,0,decision(id),family,zone).probability;
 assert.equal(rate('normal','Fastball','outside'),.25);
 assert.equal(rate('normal','Fastball','heart'),.65);
 assert.ok(rate('attack_early','Fastball','heart')>.65);
 assert.equal(rate('attack_early','Fastball','outside'),.25);
 assert.ok(rate('fastballs','Fastball','heart')>.65);
 assert.ok(rate('fastballs','Breaking ball','edge')<.65);
 assert.ok(rate('work_count','Fastball','outside')>0);
 assert.ok(rate('work_count','Fastball','outside')<.25);
 assert.equal(rate('take_first','Fastball','heart'),0);
 // A future pitch and its result are not inputs to the chosen instruction.
 const before=decision('breaking');delete d.matchups;delete d.outcomes;
 assert.deepEqual(decision('breaking'),before);
});
test('first-pitch hunts and two-strike fallbacks end at the intended count',()=>{
 const d=behaviorData(),p=d.pitchers[0],h=d.lineup[0],c={balls:0,strikes:0};
 const first=S.chooseAction(d,p,h,c,0,{preset:'first_fastball'});
 const second=S.chooseAction(d,p,h,{...c,strikes:1},1,{preset:'first_fastball'});
 assert.equal(first.action,'Fastball');assert.equal(second.action,'swing');
 assert.equal(S.swingProbability(d,p,h,{...c,strikes:1},1,second,'Fastball','heart').probability,.65);
 for(const pr of S.presets){const count={balls:1,strikes:2},decision=S.chooseAction(d,p,h,count,3,{preset:pr.id});
 assert.equal(decision.action,'swing');assert.equal(S.swingProbability(d,p,h,count,3,decision,'Fastball','outside').probability,.25);}
});
test('appearance schedules follow each hitter, including walks and fourth-plus inheritance',()=>{
 const d=behaviorData();for(const cell of Object.values(d.swing_behavior.profiles))cell.probability=1;
 const schedule={defaultPreset:'normal',byPA:{1:'take_first',2:'fastballs','4plus':'take_first'}};
 const t={2:schedule,3:S.defaultSchedule(),4:S.defaultSchedule()},before=JSON.stringify(t);
 const g=S.simulate(d,{pitcherId:1,tendencies:t,innings:9,seed:8});
 const a=g.records.filter(r=>r.hitterId===2),b=g.records.filter(r=>r.hitterId===3);
 assert.deepEqual(a.slice(0,5).map(r=>[r.appearance,r.preset]),[[1,'take_first'],[2,'fastballs'],[3,'normal'],[4,'take_first'],[5,'take_first']]);
 assert.equal(a[0].pitches[0].swung,false);assert.equal(a[1].pitches.length,1);
 assert.equal(b[0].preset,'normal');assert.equal(JSON.stringify(t),before);
 assert.throws(()=>S.forAppearance({defaultPreset:'unknown'},1),/Unknown hitter preset/);
});
test('preset simulation rejects missing behavior data rather than silently using perfect recognition',()=>{
 const d=data();assert.throws(()=>S.simulate(d,{pitcherId:1,tendencies:{2:S.defaultSchedule()},innings:1}),/Rebuild/);
});
test('a walk consumes a scheduled appearance just like a hit or strikeout',()=>{
 const d=behaviorData();d.locations['1|R|Fastball']=[[0,.5,95,'FF','heart'],[2,.5,95,'FF','outside'],[2,.5,95,'FF','outside'],[2,.5,95,'FF','outside']];
 for(const [key,c] of Object.entries(d.swing_behavior.profiles))c.probability=key.endsWith('outside')?0:1;
 const plan={defaultPreset:'normal',byPA:{1:'take_first',2:'work_count'}};
 const g=S.simulate(d,{pitcherId:1,tendencies:Object.fromEntries(d.lineup.map(h=>[h.id,plan])),innings:9,seed:5});
 assert.ok(g.records.some(r=>r.terminal==='walk'));
 for(const h of d.lineup){const records=g.records.filter(r=>r.hitterId===h.id);assert.equal(records[1].preset,'work_count');assert.deepEqual(records.map(r=>r.appearance),records.map((_,i)=>i+1));}
});
test('custom rules replace the stored preset rather than accidentally stacking multipliers',()=>{
 const d=behaviorData(),p=d.pitchers[0],h=d.lineup[0],count={balls:0,strikes:0};
 const decision=S.chooseAction(d,p,h,count,0,{preset:'fastballs',advanced:{base:S.defaultPlan(),byCount:{}}});
 assert.equal(decision.custom,true);
 assert.equal(S.swingProbability(d,p,h,count,0,decision,'Fastball','heart').probability,.65);
});

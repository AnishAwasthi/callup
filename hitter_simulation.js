/* Simplified offensive innings. No opposing offense, bullpen, or win model. */
const HitterSimulation = (() => {
  // These odds multipliers are disclosed game assumptions, not fitted coaching effects.
  const presets = [
    {id:'normal',name:'Normal approach',cue:'Trust your usual approach.',detail:'Use this hitter’s observed swing and chase tendencies at each count.',style:'normal'},
    {id:'attack_early',name:'Attack early',cue:'Be ready for a good pitch immediately.',detail:'Offer more often at early-count strikes; keep the usual chase tendency.',style:'early',heart:1.7,edge:1.4,outside:1},
    {id:'first_fastball',name:'Hunt first-pitch fastball',cue:'Look for a fastball you can drive on pitch one.',detail:'Favor a fastball in the middle on pitch one, then return to normal.',style:'first',family:'Fastball',target:1.7,other:.35},
    {id:'fastballs',name:'Hunt fastballs',cue:'Look hard until you have to adjust.',detail:'Favor fastballs and pass on more other pitches. Return to normal with two strikes.',style:'hunt',family:'Fastball',target:1.7,other:.35},
    {id:'breaking',name:'Sit breaking ball',cue:'Look for a breaking pitch in your spot.',detail:'Favor breaking balls, especially the middle. Return to normal with two strikes.',style:'hunt',family:'Breaking ball',target:1.7,other:.35},
    {id:'work_count',name:'Work the count',cue:'Make him give you a good pitch.',detail:'Offer less often early, particularly at the edges. Return to normal with two strikes.',style:'patient'},
    {id:'take_first',name:'Take first pitch',cue:'Take one, then compete.',detail:'Always take the first pitch, then use the hitter’s normal approach.',style:'take'},
    {id:'wait_breaking',name:'Wait for your breaking ball',cue:'Be patient for a breaking pitch you can handle.',detail:'Pass on more non-breaking pitches early. Return to normal with two strikes; never force fouls.',style:'hunt',family:'Breaking ball',target:1.7,other:.2,edge:.7}
  ];
  function preset(id){const p=presets.find(p=>p.id===id);if(!p)throw new Error('Unknown hitter preset: '+id);return p;}
  function defaultSchedule(){return {defaultPreset:'normal',byPA:{},advanced:null};}
  function forAppearance(plan,appearance){
    if(!plan||!Object.hasOwn(plan,'defaultPreset'))return plan||defaultPlan();
    const id=plan.byPA?.[String(appearance)]||(appearance>=4?plan.byPA?.['4plus']:null)||plan.defaultPreset;
    preset(id);return {preset:id,advanced:plan.advanced};
  }
  function swingProbability(data,pitcher,batter,count,seen,decision,family,zone){
    const cell=data.swing_behavior?.profiles?.[`${batter.id}|${pitcher.hand}|${count.balls}|${count.strikes}|${family}|${zone}`];
    if(!cell||!Number.isFinite(cell.probability))throw new Error('Swing-behavior data is missing. Rebuild the team simulator data.');
    let probability=cell.probability,multiplier=1;
    if(decision.action==='take')return {probability:0,baseline:probability,sample:cell.pitches};
    const p=preset(decision.custom?'normal':decision.preset);
    if(p.style==='early'&&seen<2&&count.strikes<2)multiplier=p[zone];
    if(p.style==='patient'&&count.strikes<2)multiplier=count.strikes===0?{heart:.85,edge:.55,outside:.6}[zone]:{heart:1,edge:.8,outside:.75}[zone];
    if(p.family&&count.strikes<2&&(p.style!=='first'||seen===0)){
      const recognition=decision.modelOptions?.familyRecognition??1;
      const q=forecastBeforePitch(data,pitcher,batter,count).context.probabilities[p.family]||0;
      const familyFactor=recognition*(family===p.family?p.target:p.other)+(1-recognition)*(q*p.target+(1-q)*p.other);
      const locationFactor=decision.modelOptions?.huntLocation===false?1:(zone==='heart'?1.15:zone==='outside'?.6:(p.edge||1));
      multiplier=familyFactor*locationFactor;
    }
    // A custom threshold policy still uses imperfect observed offers/chases.
    if(decision.custom&&decision.action!=='swing')multiplier*=family===decision.action?1.7:.35;
    multiplier=Math.pow(multiplier,decision.modelOptions?.presetStrength??1);
    probability=probability<=0?0:probability>=1?1:(multiplier*probability)/(1-probability+multiplier*probability);
    return {probability,baseline:cell.probability,sample:cell.pitches};
  }
  const managerPolicies={off:null,balanced:{starterPitches:90,starterRuns:4,reliefPitches:25,reliefRuns:2,reliefOuts:6},early:{starterPitches:75,starterRuns:3,reliefPitches:20,reliefRuns:2,reliefOuts:3},long:{starterPitches:105,starterRuns:5,reliefPitches:30,reliefRuns:3,reliefOuts:6}};
  function callRegion(x,z){if(Math.abs(x)<=17/24&&z>=0&&z<=1)return Math.abs(x)<=17/24*2/3&&z>=.2&&z<=.8?'heart':'edge';return Math.abs(x)<=17/24+.15&&z>=-.1&&z<=1.1?'fringe':'waste';}
  function calledStrikeProbability(data,pitcher,side,count,loc){return data.called_strikes?.[`${pitcher.id}|${side}|${count.balls}|${count.strikes}|${callRegion(loc[0],loc[1])}`]?.probability??(loc[4]==='outside'?0:1);}
  function chooseReliever(data,used,game,batterIndex){
    const available=data.pitchers.filter(p=>p.role==='bullpen'&&!used.has(p.id));
    if(!available.length)return null;
    const closer=available.find(p=>p.id===695243);if(game.inning>=8&&closer)return closer;
    const next=Array.from({length:3},(_,i)=>data.lineup[(batterIndex+i)%data.lineup.length]);
    const left=next.filter(h=>h.side==='L').length;
    if(left>=2){const l=available.find(p=>p.hand==='L');if(l)return l;}
    return available.find(p=>p.id!==695243)||available[0];
  }
  function removalReason(policy,stint,isStarter,atBoundary){
    if(!policy||!(stint.battersFaced>=3||atBoundary))return null;
    if(stint.pitches>=(isStarter?policy.starterPitches:policy.reliefPitches))return 'pitch limit';
    if(stint.runsDuringStint>=(isStarter?policy.starterRuns:policy.reliefRuns))return 'runs during stint';
    if(!isStarter&&stint.outs>=policy.reliefOuts)return 'relief outs limit';
    return null;
  }
  function rng(seed) { return () => {seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;}; }
  function weighted(values, random) {let r=random()*values.reduce((a,b)=>a+b,0);for(let i=0;i<values.length;i++){r-=values[i];if(r<0)return i;}return values.length-1;}
  function attacks(action,family,zone) {return action!=='take'&&zone!=='outside'&&(action==='swing'||action===family||zone==='heart');}
  function advanceBases(bases, result, hitterId) {
    const next=bases.slice(), scored=[];let outs=0;
    if(result==='walk') {
      if(next[0]!==null) {if(next[1]!==null){if(next[2]!==null)scored.push(next[2]);next[2]=next[1];}next[1]=next[0];}
      next[0]=hitterId;
    } else if(['single','double','triple','home_run'].includes(result)) {
      const steps={single:1,double:2,triple:3,home_run:4}[result];
      next.fill(null);
      for(let i=0;i<3;i++)if(bases[i]!==null){if(i+steps>=3)scored.push(bases[i]);else next[i+steps]=bases[i];}
      if(steps===4)scored.push(hitterId);else next[steps-1]=hitterId;
    } else outs=1; // Every non-hit ball in play is one out in this simplified game.
    return {bases:next,scored,outs};
  }
  function applyTerminal(game,result,hitterId) {
    const change=advanceBases(game.bases,result,hitterId);
    game.bases=change.bases;game.runs+=change.scored.length;game.inningOuts+=change.outs;
    game.runsByInning[game.inning-1]+=change.scored.length;
    if(game.inningOuts===3){game.leftOnBase+=game.bases.filter(x=>x!==null).length;game.bases=[null,null,null];if(game.inning>=game.innings)game.gameFinished=true;else{game.inning++;game.inningOuts=0;}}
    return change;
  }
  function draw(data,pitcher,batter,count,action,pitchRandom,outcomeRandom,decision=null,seen=0) {
    const side=batter.side==='S'?(pitcher.hand==='R'?'L':'R'):batter.side;
    const prefix=`${pitcher.id}|${side}`,c=data.contexts[`${prefix}|${count.balls}|${count.strikes}|${count.previous||'none'}`];
    const family=data.families[weighted(data.families.map(f=>c.probabilities[f]),pitchRandom)];
    const specific=data.locations[`${prefix}|${count.balls}|${count.strikes}|${family}`]||[],broad=data.locations[`${prefix}|${family}`]||[];
    let source=pitchRandom()<specific.length/(specific.length+20)?specific:broad;if(!source.length)source=broad;
    const loc=source[Math.floor(pitchRandom()*source.length)];
    const offer=decision?.preset?swingProbability(data,pitcher,batter,count,seen,decision,family,loc[4]):null;
    const swung=offer?pitchRandom()<offer.probability:attacks(action,family,loc[4]);
    const countModel=decision?.preset&&decision.modelOptions?.countOutcomes===true?data.count_matchups?.[`${pitcher.id}|${batter.id}|${family}|${loc[4]}|${count.balls}|${count.strikes}`]:null;
    const outcomes=countModel||data.matchups[`${pitcher.id}|${batter.id}|${family}|${loc[4]}`];
    const callP=decision?.preset&&decision.modelOptions?.calledStrikes!==false?calledStrikeProbability(data,pitcher,side,count,loc):(loc[4]==='outside'?0:1);
    const result=swung?data.outcomes[weighted(outcomes.probabilities,outcomeRandom)]:(pitchRandom()<callP?'called_strike':'ball');
    return {family,x:loc[0],z:loc[1],speed:loc[2],code:loc[3],zone:loc[4],swung,result,action,...(offer?{swingProbability:offer.probability,baselineSwingProbability:offer.baseline}: {})};
  }
  function transition(count,result) {
    let {balls,strikes}=count,terminal=null;
    if(result==='ball'){balls++;if(balls===4)terminal='walk';}
    else if(['miss','foul_tip','called_strike'].includes(result)){strikes++;if(strikes===3)terminal='strikeout';}
    else if(result==='foul')strikes=Math.min(2,strikes+1);
    else if(['single','double','triple','home_run'].includes(result))terminal='hit';
    else terminal='in_play_out';
    return {balls,strikes,terminal};
  }
  const defaultPlan=()=>({target:'any',minFamily:.55,minStrike:0,takeFirst:false,seePitches:0,protectTwoStrikes:true,fallback:'swing'});
  function settings(plan,count){return {...defaultPlan(),...(plan?.base||plan||{}),...(plan?.byCount?.[`${count.balls}-${count.strikes}`]||{})};}
  const forecastCache=new WeakMap();
  function forecastBeforePitch(data,pitcher,batter,count){
    const side=batter.side==='S'?(pitcher.hand==='R'?'L':'R'):batter.side;
    const prefix=`${pitcher.id}|${side}`,context=data.contexts[`${prefix}|${count.balls}|${count.strikes}|${count.previous||'none'}`];
    const cacheKey=`${prefix}|${count.balls}|${count.strikes}|${count.previous||'none'}`;
    let cache=forecastCache.get(data);if(!cache){cache=new Map();forecastCache.set(data,cache);}if(cache.has(cacheKey))return cache.get(cacheKey);
    let strike=0;
    for(const family of data.families){const p=context.probabilities[family]||0;if(!p)continue;
      const specific=data.locations[`${prefix}|${count.balls}|${count.strikes}|${family}`]||[],broad=data.locations[`${prefix}|${family}`]||[];
      const w=specific.length/(specific.length+20);
      for(const [pool,weight] of [[specific,w],[broad,1-w]])if(pool.length)strike+=p*weight*pool.reduce((n,loc)=>n+calledStrikeProbability(data,pitcher,side,count,loc),0)/pool.length;
    }
    const result={strike,context};cache.set(cacheKey,result);return result;
  }
  function chooseAction(data,pitcher,batter,count,seen,plan){
    if(plan?.preset){
      const p=preset(plan.preset),f=forecastBeforePitch(data,pitcher,batter,count);
      if(plan.advanced){const d=chooseAction(data,pitcher,batter,count,seen,plan.advanced);return {...d,preset:p.id,custom:true};}
      const firstTake=p.style==='take'&&seen===0;
      const target=p.family&&count.strikes<2&&(p.style!=='first'||seen===0)?p.family:null;
      return {action:firstTake?'take':target||'swing',preset:p.id,family:target||undefined,
        familyProbability:target?f.context.probabilities[target]||0:undefined,strikeProbability:f.strike,
        reason:firstTake?'Take first pitch':count.strikes===2?'Normal approach with two strikes':p.name};
    }
    if(typeof plan==='string')return {action:plan,reason:'Fixed approach'};
    const cfg=settings(plan,count),f=forecastBeforePitch(data,pitcher,batter,count);
    if(cfg.protectTwoStrikes&&count.strikes===2)return {action:'swing',reason:'Two-strike protection',strikeProbability:f.strike};
    if((cfg.takeFirst&&seen===0)||seen<Number(cfg.seePitches))return {action:'take',reason:'Wait for pitches',strikeProbability:f.strike};
    if(f.strike<Number(cfg.minStrike))return {action:'take',reason:'Strike probability below threshold',strikeProbability:f.strike};
    if(cfg.target==='any')return {action:'swing',reason:'Attack zone',strikeProbability:f.strike};
    const family=cfg.target==='auto'?data.families.slice().sort((a,b)=>f.context.probabilities[b]-f.context.probabilities[a])[0]:cfg.target;
    const probability=f.context.probabilities[family]||0;
    return {action:probability>=Number(cfg.minFamily)?family:cfg.fallback,
      reason:probability>=Number(cfg.minFamily)?'Hunt selected family':'Family probability below threshold',
      strikeProbability:f.strike,family,familyProbability:probability};
  }
  function simulate(data,{pitcherId,tendencies,innings=1,seed=42,startBatter=0,bullpenPolicy='off',modelOptions={}}) {
    if(!Number.isInteger(innings)||innings<1||innings>9)throw new Error('Choose 1–9 offensive innings.');
    let pitcher=data.pitchers.find(p=>p.id===pitcherId);if(!pitcher)throw new Error('Unknown pitcher.');
    const game={innings,inning:1,inningOuts:0,bases:[null,null,null],runs:0,runsByInning:Array(innings).fill(0),leftOnBase:0,gameFinished:false,records:[],batter:startBatter};
    if(!Object.hasOwn(managerPolicies,bullpenPolicy))throw new Error('Unknown bullpen policy');
    const policy=managerPolicies[bullpenPolicy],used=new Set([pitcherId]);
    const newStint=p=>({id:p.id,name:p.name,pitches:0,battersFaced:0,outs:0,runsDuringStint:0,entryInning:game.inning,entryOuts:game.inningOuts,inherited:game.bases.filter(x=>x!==null).length});
    game.pitching=[newStint(pitcher)];game.pitchingChanges=[];game.bullpenExhausted=false;
    const pitchRandom=rng(seed),outcomeRandom=rng(seed^0x9e3779b9),appearances={};
    while(!game.gameFinished){
      if(game.records.length>=2000)throw new Error('Simulation limit reached before all innings completed.');
      const oldStint=game.pitching.at(-1),boundary=game.records.length>0&&game.records.at(-1).inning!==game.inning;
      const reason=removalReason(policy,oldStint,game.pitching.length===1,boundary);
      if(reason){const replacement=chooseReliever(data,used,game,game.batter);if(replacement){game.pitchingChanges.push({from:pitcher.name,to:replacement.name,reason,inning:game.inning,outs:game.inningOuts,previousPitches:oldStint.pitches,afterPA:game.records.length});pitcher=replacement;used.add(pitcher.id);game.pitching.push(newStint(pitcher));}else game.bullpenExhausted=true;}
      const stint=game.pitching.at(-1);
      const batter=data.lineup[game.batter],appearance=(appearances[batter.id]||0)+1,plan=forAppearance(tendencies[batter.id],appearance),count={balls:0,strikes:0,previous:null},pitches=[];
      let step;
      do {
        if(pitches.length>=300)throw new Error('Plate appearance exceeded the simulation limit.');
        const decision=chooseAction(data,pitcher,batter,count,pitches.length,plan);decision.modelOptions=modelOptions;
        const pitch=draw(data,pitcher,batter,count,decision.action,pitchRandom,outcomeRandom,decision,pitches.length);pitch.decision=decision;Object.assign(pitch,{ballsBefore:count.balls,strikesBefore:count.strikes,previousBefore:count.previous});pitches.push(pitch);
        step=transition(count,pitch.result);Object.assign(count,step,{previous:pitch.family});
      }while(!step.terminal);
      const last=pitches.at(-1),result=step.terminal==='hit'?last.result:step.terminal;
      const inning=game.inning,change=applyTerminal(game,result,batter.id);
      stint.pitches+=pitches.length;stint.battersFaced++;stint.outs+=change.outs;stint.runsDuringStint+=change.scored.length;
      appearances[batter.id]=appearance;
      game.records.push({hitterId:batter.id,name:batter.name,pitcherId:pitcher.id,pitcherName:pitcher.name,appearance,preset:plan?.preset||null,custom:Boolean(plan?.advanced),terminal:step.terminal,pitches,inning,scoredIds:change.scored});
      game.batter=(game.batter+1)%data.lineup.length;
    }
    return game;
  }
  function expectation(scores) {
    if(!scores.length)return null;
    const mean=scores.reduce((a,b)=>a+b,0)/scores.length;
    const variance=scores.length>1?scores.reduce((s,x)=>s+(x-mean)**2,0)/(scores.length-1):0;
    const se=Math.sqrt(variance/scores.length);
    return {mean,simulations:scores.length,lower:Math.max(0,mean-1.96*se),upper:mean+1.96*se};
  }
  return {rng,attacks,advanceBases,applyTerminal,draw,transition,simulate,expectation,defaultPlan,settings,forecastBeforePitch,chooseAction,presets,preset,defaultSchedule,forAppearance,swingProbability,calledStrikeProbability,callRegion,managerPolicies,removalReason,chooseReliever};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=HitterSimulation;

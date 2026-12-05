/* Simplified offensive innings. No opposing offense, bullpen, or win model. */
const HitterSimulation = (() => {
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
  function draw(data,pitcher,batter,count,action,pitchRandom,outcomeRandom) {
    const side=batter.side==='S'?(pitcher.hand==='R'?'L':'R'):batter.side;
    const prefix=`${pitcher.id}|${side}`,c=data.contexts[`${prefix}|${count.balls}|${count.strikes}|${count.previous||'none'}`];
    const family=data.families[weighted(data.families.map(f=>c.probabilities[f]),pitchRandom)];
    const specific=data.locations[`${prefix}|${count.balls}|${count.strikes}|${family}`]||[],broad=data.locations[`${prefix}|${family}`]||[];
    let source=pitchRandom()<specific.length/(specific.length+20)?specific:broad;if(!source.length)source=broad;
    const loc=source[Math.floor(pitchRandom()*source.length)],swung=attacks(action,family,loc[4]);
    const result=swung?data.outcomes[weighted(data.matchups[`${pitcher.id}|${batter.id}|${family}|${loc[4]}`].probabilities,outcomeRandom)]:(loc[4]==='outside'?'ball':'called_strike');
    return {family,x:loc[0],z:loc[1],speed:loc[2],code:loc[3],zone:loc[4],swung,result,action};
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
  function forecastBeforePitch(data,pitcher,batter,count){
    const side=batter.side==='S'?(pitcher.hand==='R'?'L':'R'):batter.side;
    const prefix=`${pitcher.id}|${side}`,context=data.contexts[`${prefix}|${count.balls}|${count.strikes}|${count.previous||'none'}`];
    let strike=0;
    for(const family of data.families){const p=context.probabilities[family]||0;if(!p)continue;
      const specific=data.locations[`${prefix}|${count.balls}|${count.strikes}|${family}`]||[],broad=data.locations[`${prefix}|${family}`]||[];
      const w=specific.length/(specific.length+20);
      for(const [pool,weight] of [[specific,w],[broad,1-w]])if(pool.length)strike+=p*weight*pool.filter(x=>x[4]!=='outside').length/pool.length;
    }
    return {strike,context};
  }
  function chooseAction(data,pitcher,batter,count,seen,plan){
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
  function simulate(data,{pitcherId,tendencies,innings=1,seed=42,startBatter=0}) {
    if(!Number.isInteger(innings)||innings<1||innings>9)throw new Error('Choose 1–9 offensive innings.');
    const pitcher=data.pitchers.find(p=>p.id===pitcherId);if(!pitcher)throw new Error('Unknown pitcher.');
    const game={innings,inning:1,inningOuts:0,bases:[null,null,null],runs:0,runsByInning:Array(innings).fill(0),leftOnBase:0,gameFinished:false,records:[],batter:startBatter};
    const pitchRandom=rng(seed),outcomeRandom=rng(seed^0x9e3779b9);
    while(!game.gameFinished){
      if(game.records.length>=2000)throw new Error('Simulation limit reached before all innings completed.');
      const batter=data.lineup[game.batter],plan=tendencies[batter.id]||defaultPlan(),count={balls:0,strikes:0,previous:null},pitches=[];
      let step;
      do {
        if(pitches.length>=300)throw new Error('Plate appearance exceeded the simulation limit.');
        const decision=chooseAction(data,pitcher,batter,count,pitches.length,plan);
        const pitch=draw(data,pitcher,batter,count,decision.action,pitchRandom,outcomeRandom);pitch.decision=decision;Object.assign(pitch,{ballsBefore:count.balls,strikesBefore:count.strikes,previousBefore:count.previous});pitches.push(pitch);
        step=transition(count,pitch.result);Object.assign(count,step,{previous:pitch.family});
      }while(!step.terminal);
      const last=pitches.at(-1),result=step.terminal==='hit'?last.result:step.terminal;
      const inning=game.inning,change=applyTerminal(game,result,batter.id);
      game.records.push({hitterId:batter.id,name:batter.name,terminal:step.terminal,pitches,inning,scoredIds:change.scored});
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
  return {rng,attacks,advanceBases,applyTerminal,draw,transition,simulate,expectation,defaultPlan,settings,forecastBeforePitch,chooseAction};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=HitterSimulation;

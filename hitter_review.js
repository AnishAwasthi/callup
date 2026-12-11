/* Completed-plate-appearance review for the focused hitter-tendency drill. */
const HitterReview = (() => {
  const families = new Set(['Fastball', 'Breaking ball', 'Offspeed']);
  function empty(id, name) {
    return {id, name, pa:0, pitches:0, runs:0, hits:0, walks:0, strikeouts:0, swings:0,
      misses:0, fouls:0, chases:0, outsidePitches:0, calledStrikes:0, zoneSwings:0, zoneMisses:0, targetSwings:0, targetMisses:0, actions:{}};
  }
  const fields = ['pa','pitches','runs','hits','walks','strikeouts','swings','misses','fouls',
    'zoneSwings','zoneMisses','targetSwings','targetMisses','chases','outsidePitches','calledStrikes'];
  function rates(row) {
    const actions=Object.keys(row.actions);
    return {...row,tendency:actions.length===1?actions[0]:actions.length?'Mixed':'—', pitchesPerPA:row.pa ? row.pitches/row.pa : null,
      whiffRate:row.swings ? row.misses/row.swings : null,
      zoneWhiffRate:row.zoneSwings ? row.zoneMisses/row.zoneSwings : null,
      targetWhiffRate:row.targetSwings ? row.targetMisses/row.targetSwings : null};
  }
  function build(records, lineup=[]) {
    const hitters = new Map(lineup.map(h=>[h.id,empty(h.id,h.name)]));
    for (const record of records) {
      if (!hitters.has(record.hitterId)) hitters.set(record.hitterId,empty(record.hitterId,record.name));
      const row=hitters.get(record.hitterId);
      row.pa++; row.pitches+=record.pitches.length;
      row.hits+=record.terminal==='hit'; row.walks+=record.terminal==='walk';
      row.strikeouts+=record.terminal==='strikeout';
      for (const id of record.scoredIds||[]) {if(!hitters.has(id))hitters.set(id,empty(id,'Runner '+id));hitters.get(id).runs++;}
      for (const p of record.pitches) {
        if(p.action)row.actions[p.action]=(row.actions[p.action]||0)+1;
        row.outsidePitches+=p.zone==='outside'; row.chases+=p.swung&&p.zone==='outside'; row.calledStrikes+=p.result==='called_strike';
        if (!p.swung) continue;
        row.swings++;
        const missed=p.result==='miss', inside=p.zone!=='outside';
        row.misses+=missed; row.fouls+=p.result==='foul'||p.result==='foul_tip';
        row.zoneSwings+=inside; row.zoneMisses+=inside&&missed;
        const targeted=families.has(p.action)&&p.action===p.family;
        row.targetSwings+=targeted; row.targetMisses+=targeted&&missed;
      }
    }
    const total=empty(null,'Lineup');
    for (const row of hitters.values()) for (const field of fields) total[field]+=row[field];
    return {totals:rates(total), hitters:[...hitters.values()].map(rates)};
  }
  return {build};
})();
if (typeof module!=='undefined' && module.exports) module.exports=HitterReview;

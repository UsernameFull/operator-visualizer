// Source positions stay in the original character/line coordinate system.
export function mlirOwnership(source){
  const tokens=[], starts=[0], bodies=[];
  for(let i=0;i<source.length;i++)if(source[i]==='\n')starts.push(i+1);
  const lexical=/\/\/[^\n]*|\/\*|"(?:\\[\s\S]|[^"\\])*"|->|[\w.$!#-]+|[^\s]/g;
  const clean=source.split('');
  let match;
  while((match=lexical.exec(source))){
    const [s]=match, pos=match.index;
    if(s.startsWith('//') || s==='/*'){
      if(s==='/*'){
        const delimiters=/\/\*|\*\//g;
        delimiters.lastIndex=lexical.lastIndex;
        let depth=1,delimiter;
        while(depth && (delimiter=delimiters.exec(source)))depth+=delimiter[0]==='/*' ? 1 : -1;
        lexical.lastIndex=depth ? source.length : delimiters.lastIndex;
      }
      for(let j=pos;j<lexical.lastIndex;j++)if(clean[j]!=='\n')clean[j]=' ';
    }else tokens.push({s,pos});
  }
  const cleaned=clean.join('');
  const token=i=>tokens[i]?.s;
  function afterGroup(i,open,close){
    let depth=1;
    while(++i<tokens.length){
      if(token(i)===open)depth++;
      if(token(i)===close && !--depth)return i+1;
    }
    return tokens.length;
  }
  for(let i=0;i<tokens.length;i++){
    if(token(i)!=='func.func')continue;
    let j=i+1;
    if(['public','private','nested'].includes(token(j)))j++;
    if(token(j++)!=='@')continue;
    const raw=token(j++);
    if(!raw || token(j)!=='(')continue;
    j=afterGroup(j,'(',')');
    if(token(j)==='->'){
      j=token(++j)==='(' ? afterGroup(j,'(',')') : j+1;
      if(token(j)==='<')j=afterGroup(j,'<','>');
    }
    if(token(j)==='attributes' && token(j+1)==='{')j=afterGroup(j+1,'{','}');
    if(token(j)!=='{')continue;
    const end=afterGroup(j,'{','}')-1;
    if(token(end)!=='}')continue;
    const name=raw.startsWith('"') ? raw.slice(1,-1).replace(/\\([a-fA-F0-9]{2}|.)/g,
      (_,c)=>c.length===2 ? String.fromCharCode(parseInt(c,16)) : c) : raw;
    bodies.push({name,start:tokens[j].pos+1,end:tokens[end].pos});
    i=end;
  }
  return {
    owner(line,column){
      const offset=starts[line-1]+column-1;
      if(!(column>=1 && offset<(starts[line]??source.length)))return;
      return bodies.find(body=>body.start<=offset && offset<body.end)?.name;
    },
    bodyLine(name,line){
      const start=starts[line-1],end=starts[line]??source.length;
      const body=bodies.find(b=>b.name===name && b.start<end && start<b.end);
      if(!body)return '';
      const left=Math.max(start,body.start);
      return ' '.repeat(left-start)+cleaned.slice(left,Math.min(body.end,end)).trimEnd();
    }
  };
}

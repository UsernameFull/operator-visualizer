// Stage-site adapter for the attested A5 smoke test. The IR has logical tiles,
// but physical UB allocation belongs to a later pass.
export function pto({bytes,path,options}){
 const source=bytes.toString('utf8'), lines=source.split(/\r?\n/),nodes=[];
 let active=false,found=false;
 const defs=new Map(),producer=new Map();
 for(let i=0;i<lines.length;i++){
   const line=lines[i].trim(), signature=line.match(/^func.func @(\w+)\(/);
   if(signature){active=signature[1]===options.entry;found ||= active;continue}
   if(!active)continue;
   if(line==='}'){active=false;continue}
   if(!line||line.startsWith('//')||line==='return')continue;
   if(line.startsWith('%')){
     const m=line.match(/^(%\w+)\s*=\s*([\w.]+)/);
     if(!m||!['arith.constant','pto.make_tensor_view','pto.partition_view','pto.alloc_tile'].includes(m[2]))throw Error(path+':'+(i+1)+': unknown definition');
     defs.set(m[1],m[2]);continue
   }
   if(!line.startsWith('pto.'))continue;
   const m=line.match(/^pto\.(tload|tadd|tstore) ins\(([^:]+):/);
   if(!m)throw Error(path+':'+(i+1)+': unsupported PTO operation');
   const location=i+1,inputs=m[2].match(/%\w+/g);let full=line;
   while(!full.includes('outs(')&&i+1<lines.length)full+=' '+lines[++i].trim();
   const dest=full.match(/outs\((%\w+)/)?.[1];
   if(!dest||![...inputs,dest].every(id=>defs.has(id)))throw Error(path+':'+location+': unresolved operands');
   const stage={tload:'load',tadd:'vadd',tstore:'store'}[m[1]],id='n'+nodes.length;
   const kind=m[1]==='tadd'?'compute':'transfer';
   nodes.push({id,stage,kind,coreType:'vector',line:location,column:5,reads:[],writes:[],after:inputs.map(v=>producer.get(v)).filter(Boolean),inputs,output:dest});
   producer.set(dest,id);
 }
 if(!found||!nodes.length)throw Error(path+':1:1: entry not found or empty');
 return {name:options.entry,source,nodes,granularity:'logical PTO stage sites',
   capabilities:{physicalRanges:false,representativeRoutes:false}};
}

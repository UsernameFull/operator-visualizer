/** Default M64 two-level solve and fused W/U; no numerical or hardware timing simulation. */
import {createKdaStage, tileKeys, KiB, source} from './builder.mjs';

const widePath = 'flash_kda_npu/csrc/ascendc/fwd_kernel1_solve_wide.cpp';
const assemblyPath = 'flash_kda_npu/csrc/ascendc/fwd_kernel1_solve_assemble.cpp';
const cubePath = 'flash_kda_npu/csrc/ascendc/fwd_kernel1_solve_cube.cpp';
const fusedPath = 'flash_kda_npu/csrc/ascendc/fwd_kernel1_solve_fused.cpp';
const solve950Path = 'flash_kda_npu/csrc/ascendc950/solve.h';
const common950Path = 'flash_kda_npu/csrc/ascendc950/common.h';
const evidence = (path, line, label) => [source(path, line, label)];
const boundaryNote = {kind:'assumption',label:'只展开代表 slice 的四个有效 chunk/head；ascendc.py:444–463 的 wide_done / wait_event 与 caller stream join 为控制边界，不宣称两个 kernel 同一物理核或实测重叠。'};
const wideProjectionNote = {kind:'assumption',label:'wide UB 源码为 [row, instance, lane] 交错；本图按独立 instance 展开紧凑逻辑版本，保留 NC12 完整预留预算。事件次序按内核的三段结构展开：全部装载 → MTE2_V 等待 → 全部向量计算 → V_MTE3 等待 → 全部写回；不代表向量指令发射顺序、物理地址或实测时间。'};

export async function buildKdaSolve(arch) {
  const b = createKdaStage(arch, 'solve', `KDA · ${arch === '950' ? '950' : 'A3'} · Solve / WU`,
    'M64 / D128，H0/H1 各两个 chunk。32×32 对角求逆、两次 Cube coupling、BF16 完整逆矩阵与 W / FP32 U。');
  const {spec, tensor, slot, version, gm, ref, compute, sync, release, transfer} = b;
  const direct950 = arch === '950';
  spec.metadata.configuration = {chunk:64,dim:128,wideSubblocks:2,wideBatch:12,wideParentChunks:6,
    selectedParentChunks:4,fusedChunksPerBlock:2,solveVf:direct950,solveL1:false,preCv:false};
  spec.metadata.formulas = {diagonal:'X11=(I+L11)^-1; X22=(I+L22)^-1',
    negatedCoupling:'Lneg21=BF16_RINT(-L21)',firstPass:'P16=BF16_RINT(Lneg21 @ X11)',
    secondPass:'X21=BF16_RINT(X22 @ P16)',inverse:'X=[[X11,0],[X21,X22]]',
    W:'W=BF16_RINT(X @ Rk)',U:'U=FP32(X @ Rv)'};
  spec.metadata.formulaNotes = [
    '符号：L 为 64×64 严格下三角（FP32，来自 Pre-Gram）；M=64、D=128；wide 按 NC=12 个 chunk、SB=2 个 32×32 对角块展开，本图取 4 个有效 chunk；I32 是 host 预置的单位阵常量；BF16_RINT 为 F322BF16 舍入。',
    '对角求逆：逐行代入 Xi[i,:]=I[i,:]+Σ_{j<i}(−Lii[i,j])·Xi[j,:]，第 i 行只读已提交的 j<i 行。950 每行调用 SolveRowVF；A3 用 Adds 写单位阵行、Brcb 广播系数、MulAddDst 累加。',
    '第一次 coupling：P32=Lneg21 @ X11 为 32×32×32 MMAD，P16=BF16_RINT(P32)。950 把 P16 写进 GM 的 X21 临时区再重载，A3 直接留在 L1。',
    '第二次 coupling：X21=BF16_RINT(X22 @ P16)，写回 A16 的 [32:64, 0:32]；upper-right 由 zero16 显式写 0，得到完整 X=[[X11,0],[X21,X22]]。',
    'W/U：各一次 64×128×64 MMAD。W 走 Fixpipe F322BF16 写回，U 走 NoQuant；按真实 CO1 NZ [N/16,M,16] 四段 64B 读、连续 ND 半行写回。'
  ];
  spec.metadata.process = [
    {title:'wide 装载',detail:'AIV_ONLY 单 block：eye 常量、8 个 32×32 对角块、4 个 L21 全部 DataCopy 进 UB，此阶段不做任何计算（fwd_kernel1_solve_wide.cpp:90–104）'},
    {title:'MTE2→V 等待',detail:'SetFlag/WaitFlag<MTE2_V>：全部搬运完成后才允许向量计算，因此不存在载入与计算的交错（:106–107）'},
    {title:'向量计算',detail:'系数取负 → L21 取负并 Cast → 零块 Duplicate+Cast → 逐行代入（32 行 × 8 个实例）→ 全部 Cast 成 BF16（:110–149）'},
    {title:'V→MTE3 等待',detail:'SetFlag/WaitFlag<V_MTE3>：所有向量结果写完后才允许写回（:151–152）'},
    {title:'wide 写回',detail:'upper-right 零块 → 8 个对角块写 A16 → 4 个 Lneg21 写 GM（:156–181）'},
    {title:'assembly（AIC_ONLY）',detail:direct950
      ? '950 逐 tile 装入 Lneg / X11，等待 PIPE_ALL 后搬入 L0 并做第一次 MMAD。P16 舍入为 BF16 后写入 GM 的 X21 临时区，再装入 X22 和重载 P16，做第二次 MMAD 并写回 X21（solve.h:32–53；common.h:45）'
      : 'A3 按 block 批量装入 Lneg / X11 / X22，等待 MTE2_MTE1 后做第一轮 MMAD 并将 P16 保留在 L1。该 block 所有 tile 完成第一轮后再做第二轮 MMAD，最后批量写回 X21（fwd_kernel1_solve_assemble.cpp:104–138）'},
    {title:'WU',detail:'每个 block 先批量装载 A16 与 RHS → 逐 chunk LoadData / LoadDataWithTranspose → 64×128×64 MMAD → Fixpipe 写 W（F322BF16）或 U（NoQuant）（solve_cube.cpp:50–120）'},
    {title:'阶段汇合',detail:'caller stream join；W（BF16）与 U（FP32）对 K2 可见（solve_fused.cpp:6–11）'}
  ];
  spec.notes = [
    'L 为严格下三角项，求逆对象是 I+L；wide 先对 L 系数取负，所以 coupling 不再额外取负。',
    '950 默认 Solve VF 开启、Solve L1 关闭：coupling 第一次 BF16 结果写 GM X21，再重载。A3 的第一次 BF16 结果保留 L1。',
    'W/U 各一次完整 64×128 MMAD；写回按两个 value=64 半片投影，不虚构额外 MMAD。',
    'WU FP32 L0C 按真实 CO1 NZ [N/16,M,16] 取数：每行64列半片来自四个64B列块；GM 目的仍按ND行写入。这与wide UB的逻辑instance投影不同。',
    '选取一个 wide block 的四个有效实例，其余两个 padded 实例不展开事件；wide UB 保留 NC=12 的源码分配预算。',
    'AIV_ONLY wide 与 AIC_ONLY fused 为不同 kernel，逻辑核组只表达前后关系；不宣称同核驻留。',
    'wide 为 AIV_ONLY 内核，按 block 分核（GetBlockIdx，无 GetSubBlockIdx）：一个代表 block 的整段求逆在单个 AIV 上完成，因此本阶段只有 AIV 0 参与，AIV 1 属于另一个 block，不在本投影内。Pre-Gram 与 K2 是 MIX_AIC_1_2 内核，用 GetSubBlockIdx 把工作分给两个 AIV，所以那两个阶段两个 AIV 都在动。',
    wideProjectionNote.label,
    'AIC 的 assembly / WU scoped TPipe 在顺序边界复用逻辑槽；偏移未测量，不表示动态 TPipe 物理地址。'
  ];

  tensor('L','L · 严格下三角项','FP32',[64,64]);
  tensor('Rk','Rk · 加权 key','BF16',[64,128]);tensor('Rv','Rv · 加权 value','BF16',[64,128]);
  tensor('eye','I32 · 单位阵','FP32',[32,32]);
  tensor('negative','−Lii · substitution 系数','FP32',[32,32]);
  tensor('inverse32','Xii · FP32 对角逆','FP32',[32,32]);tensor('inverse16','Xii · BF16 对角逆','BF16',[32,32]);
  tensor('negative32','−L21 · FP32','FP32',[32,32]);
  tensor('negative16','Lneg21 · BF16','BF16',[32,32]);
  tensor('zero32','0 · upper-right 初始化','FP32',[32,32]);tensor('zero16','0 · BF16 upper-right','BF16',[32,32]);
  tensor('A16','X · 完整三角逆','BF16',[64,64]);
  tensor('product32','P32 / X21 FP32 MMAD结果','FP32',[32,32]);tensor('product16','P16 · 舍入中间值','BF16',[32,32]);
  tensor('W32','W · FP32 MMAD累加','FP32',[64,128]);tensor('W','W · BF16','BF16',[64,128]);
  tensor('U','U · FP32','FP32',[64,128]);

  // Exact wide default buffer sizes for NC=12, NCH=6, Sub=32. VF padding belongs
  // to allocations only: it is never rendered as valid tensor data.
  let ubCursor = 0;
  const ub = (id, bytes, label) => {const result=slot(id,'ub0',ubCursor,bytes,label);ubCursor+=bytes;return result;};
  ub('wide-raw',48*KiB,'NC12 · gathered / negated diagonal');
  ub('wide-coeff',12*KiB,'NC12 · Brcb staging（950 VF不使用）');
  ub('wide-af',48*KiB+(direct950?256:0),'NC12 · FP32 inverse rows + VF padding');
  ub('wide-ab',24*KiB,'NC12 · BF16 diagonal export');
  ub('wide-eye',4*KiB+(direct950?256:0),'I32 · VF load padding');
  ub('wide-zf',4*KiB,'upper-right zero FP32');ub('wide-zb',2*KiB,'upper-right zero BF16');
  ub('wide-lower',24*KiB,'NCH6 · L21 / −L21 FP32');ub('wide-lower16',12*KiB,'NCH6 · BF16 Lneg');
  // Reusable logical AIC envelopes use max(assembly, WU) rather than summing
  // both TPipe lifetimes. During assembly, P16 lives in unused tail of L1 A.
  slot('aic-l1-a','l1',0,16*KiB,'assembly Lneg/P16 → WU A16 · 生命周期复用');
  slot('aic-l1-b','l1',16*KiB,32*KiB,'assembly Xii → WU RHS · 生命周期复用');
  slot('aic-l0-a','l0a',0,32*KiB,'两个 pass × NC2 · L0A');
  slot('aic-l0-b','l0b',0,64*KiB,'两个 pass × NC2 · L0B');
  slot('aic-l0-c','l0c',0,128*KiB,'两个 pass × NC2 · FP32 L0C');

  const eyeGm=gm('eye-gm','eye','常量 I32',{initial:true});
  spec.metadata.boundary.inputs.push({key:'eye',version:eyeGm,external:true});
  const eyeUb=version('eye-ub','eye','wide-eye','常量 I32');
  const zero32=version('zero-fp32','zero32','wide-zf','upper-right');
  const zero16=version('zero-bf16','zero16','wide-zb','upper-right');
  const inputs={}, outputs={}, inverses={}, negativeGm={}, wideExports=[];

  function rows(id,label,resource,after,from,to,path,line,fromBase,toBase,fromStride,toStride,rowBytes) {
    let end=after;
    for(let row=0;row<32;row++)end=[transfer(`${id}-r${row}`,`${label} · row${row}`,resource,end,from,to,
      evidence(path,line,'源码 strided DataCopy / Nd2Nz 装载按32行明确展开'),
      {fromOffset:fromBase+row*fromStride,toOffset:toBase+row*toStride,bytes:rowBytes})];
    return end[0];
  }
  function quantize(id,label,after,from,to,readRefs,writeRefs,path,line,metadata={}) {
    return compute(id,label,'fixpipe-cast',after,readRefs??[ref(from)],writeRefs??[ref(to)],
      [source(path,line,'Fixpipe F322BF16；FP32输入和BF16输出字节分别计量'),
        ...(direct950&&path===solve950Path?[source(common950Path,45,'StoreNd 根据 BF16 目标类型选择 F322BF16')]:[])],100,
      {metadata:{stage:'solve',dataMovement:true,...metadata}});
  }
  // One AIV-only wide block owns four selected real instances. Neither AIV1
  // nor the two padded instances are fabricated as additional active work.
  // The order below follows fwd_kernel1_solve_wide.cpp: one load batch, the
  // MTE2→V barrier, one vector-compute batch, the V→MTE3 barrier, then stores.
  const contexts=[];
  for(const [index,tile] of tileKeys.entries()) {
    const L=b.boundaryInput(`${tile}.L`,gm(`L-${tile}`,'L',tile,{initial:true}));
    const rk=b.boundaryInput(`${tile}.Rk`,gm(`Rk-${tile}`,'Rk',tile,{initial:true}));
    const rv=b.boundaryInput(`${tile}.Rv`,gm(`Rv-${tile}`,'Rv',tile,{initial:true}));
    inputs[tile]={L,rk,rv};
    const A16=gm(`inverse-${tile}`,'A16',tile);inverses[tile]=A16;
    const ng=gm(`Lneg-${tile}`,'negative16',tile);negativeGm[tile]=ng;
    const diagonals=[];
    for(let diag=0;diag<2;diag++) {
      const position=diag*6+index;
      diagonals.push({
        diag,position,
        raw:version(`raw-${tile}-d${diag}`,'L','wide-raw',tile,{offsetBytes:position*4*KiB,shape:[32,32]}),
        neg:version(`negative-${tile}-d${diag}`,'negative','wide-raw',tile,{offsetBytes:position*4*KiB}),
        af:version(`inverse32-${tile}-d${diag}`,'inverse32','wide-af',tile,{offsetBytes:position*4*KiB}),
        ab:version(`inverse16-${tile}-d${diag}`,'inverse16','wide-ab',tile,{offsetBytes:position*2*KiB})
      });
    }
    const lower=version(`lower-${tile}`,'L','wide-lower',tile,{offsetBytes:index*4*KiB,shape:[32,32]});
    const negative=version(`negative-lower-${tile}`,'negative32','wide-lower',tile,{offsetBytes:index*4*KiB});
    const lower16=version(`negative16-${tile}`,'negative16','wide-lower16',tile,{offsetBytes:index*2*KiB});
    contexts.push({index,tile,L,A16,ng,diagonals,lower,negative,lower16});
  }
  // 1) Loads: eye, every diagonal block, then every L21 block (wide:90–104).
  let wideLast=transfer('eye-load','I32 GM → UB','aiv0-mte2',[],eyeGm,eyeUb,evidence(widePath,90,'DataCopy eye，单位阵由 host 缓存准备'));
  for(const {tile,L,diagonals} of contexts) for(const {diag,raw} of diagonals)
    wideLast=rows(`gather-${tile}-d${diag}`,`${tile} · L${diag+1}${diag+1} → UB`,'aiv0-mte2',[wideLast],L,raw,widePath,93,
      diag*(32*64+32)*4,0,64*4,32*4,32*4);
  for(const {tile,L,lower} of contexts)
    wideLast=rows(`lower-gather-${tile}`,`${tile} · L21 → UB`,'aiv0-mte2',[wideLast],L,lower,widePath,102,32*64*4,0,64*4,32*4,32*4);
  // 2) MTE2→V barrier: the kernel waits for every copy before touching UB (wide:106–107).
  wideLast=sync('wide-mte2-v','全部装载完成 · MTE2→V 等待',[wideLast],[source(widePath,106,'SetFlag/WaitFlag<MTE2_V>，装载全部完成后才开始向量计算')]);
  // 3) Vector work: negate coefficients, negate L21, zero source, substitutions, cast (wide:110–149).
  for(const {tile,diagonals} of contexts) for(const {diag,raw,neg} of diagonals)
    wideLast=compute(`negate-${tile}-d${diag}`,`${tile} · 对角系数取负`,'aiv0',[wideLast],[ref(raw)],[ref(neg)],
      evidence(widePath,112,'Muls(lraw,-1)，后续递推使用负系数'),80);
  for(const {tile,lower,negative,lower16} of contexts) {
    wideLast=compute(`lower-negate-${tile}`,`${tile} · −L21`,'aiv0',[wideLast],[ref(lower)],[ref(negative)],evidence(widePath,115,'Muls(l21f,-1)，Cube吸收负号'),70);
    wideLast=compute(`lower-round-${tile}`,`${tile} · Lneg21 = BF16_RINT(−L21)`,'aiv0',[wideLast],[ref(negative)],[ref(lower16)],evidence(widePath,116,'Cast l21b,l21f,CAST_RINT'),70);
  }
  wideLast=compute('wide-zero','upper-right · Duplicate(0)','aiv0',[wideLast],[],[ref(zero32)],evidence(widePath,119,'Duplicate(zf,0)，完整32×32源避免伪DMA广播'),70);
  wideLast=compute('wide-zero-round','upper-right · BF16零','aiv0',[wideLast],[ref(zero32)],[ref(zero16)],evidence(widePath,121,'Cast zero source to BF16'),60);
  for(let row=0;row<32;row++)
    for(const {tile,diagonals} of contexts) for(const {diag,position,neg,af} of diagonals) {
      let coefficients=ref(neg,row*128,row*4);
      if(!direct950) {
        const expanded=version(`coeff-${tile}-d${diag}-r${row}`,'negative','wide-coeff',tile,{offsetBytes:position*KiB,shape:[32,8]});
        wideLast=compute(`broadcast-${tile}-d${diag}-r${row}`,`${tile} · d${diag} row${row} Brcb`,'aiv0',[wideLast],
          [ref(neg,row*128,128)],[ref(expanded)],evidence(widePath,136,'Brcb 对当前行系数扩展，逐lane用于 MulAddDst'),25);
        coefficients=ref(expanded);
      }
      const reads=[ref(eyeUb,row*128,128),coefficients,...(row?[ref(af,0,row*128)]:[])];
      wideLast=compute(`solve-${tile}-d${diag}-r${row}`,`${tile} · X${diag+1}${diag+1} row${row} ${direct950?'SolveRowVF':'Adds / MulAddDst'}`,
        'aiv0',[wideLast],reads,[ref(af,row*128,128)],
        direct950?[source(widePath,127,'每行独立 SolveRowVF，PIPE_V 完成后下一行读取'),source(solve950Path,74,'row=eye[row]+Σ(-L[row,j])*inverse[j]')]
          :evidence(widePath,135,'Adds单位阵行，MulAddDst累加此前已提交行'),35,
        {metadata:{stage:'solve',operation:'diagonal-row',tile,diagonal:diag,row,formula:'Xi[i,:]=I[i,:]+sum(j<i,-Lii[i,j]*Xi[j,:])',vf:direct950}});
    }
  for(const {tile,diagonals} of contexts) for(const {diag,af,ab} of diagonals)
    wideLast=compute(`round-${tile}-d${diag}`,`${tile} · X${diag+1}${diag+1} FP32 → BF16 RINT`,'aiv0',[wideLast],[ref(af)],[ref(ab)],
      evidence(widePath,147,'Cast ab,af，保持BF16交接舍入边界'),90);
  // 4) V→MTE3 barrier before any store (wide:151–152).
  wideLast=sync('wide-v-mte3','向量结果完成 · V→MTE3 等待',[wideLast],[source(widePath,151,'SetFlag/WaitFlag<V_MTE3>，计算完成后才写回')]);
  // 5) Stores: upper-right zeros, diagonal exports, Lneg exports (wide:156–181).
  for(const {tile,A16} of contexts)
    wideLast=rows(`zero-export-${tile}`,`${tile} · A16 upper-right=0`,'aiv0-mte3',[wideLast],zero16,A16,widePath,161,
      0,32*2,32*2,64*2,32*2);
  for(const {tile,A16,diagonals} of contexts) for(const {diag,ab} of diagonals)
    wideLast=rows(`diagonal-export-${tile}-d${diag}`,`${tile} · X${diag+1}${diag+1} → GM A16`,'aiv0-mte3',[wideLast],ab,A16,widePath,173,
      0,diag*(32*64+32)*2,32*2,64*2,32*2);
  for(const {tile,ng,lower16} of contexts)
    wideLast=transfer(`lower-export-${tile}`,`${tile} · Lneg21 UB → GM`,'aiv0-mte3',[wideLast],lower16,ng,evidence(widePath,179,'DataCopy Lneg，为coupling显式输入'));
  wideExports.push(wideLast);
  const wideDone=sync('wide-slice-done','wide slice完成 · event / fused等待',wideExports,[source(widePath,183,'PIPE_ALL完成所有GM发布'),boundaryNote,wideProjectionNote]);
  b.checkpoint('32×32 对角求逆', 'solve-h0c0-d0-r16','middle');
  b.checkpoint('wide 发布 / stream event',wideDone,'end');

  let previousBlock=wideDone;
  for(let group=0;group<2;group++) {
    const tiles=tileKeys.slice(group*2,group*2+2),assemblyValues=[];
    let previous=previousBlock;
    for(const [ch,tile] of tiles.entries()) {
      const left=version(`assembly-neg-${tile}`,'negative16','aic-l1-a',tile,{offsetBytes:ch*2*KiB,layout:'NZ'});
      const x11=version(`assembly-x11-${tile}`,'inverse16','aic-l1-b',tile,{offsetBytes:ch*4*KiB,layout:'NZ'});
      const x22=version(`assembly-x22-${tile}`,'inverse16','aic-l1-b',tile,{offsetBytes:ch*4*KiB+2*KiB,layout:'NZ'});
      assemblyValues.push({tile,ch,left,x11,x22});
    }
    function loadNeg({tile,left}, after) {
      return transfer('assembly-neg-load-'+tile,tile+' · Lneg GM → L1','aic-mte2',[after],negativeGm[tile],left,
        evidence(direct950?solve950Path:assemblyPath,direct950?34:104,'装载已经取负的coupling块'));
    }
    function loadDiagonals({tile,x11,x22}, after) {
      const end=rows('assembly-x11-load-'+tile,tile+' · X11 GM → L1','aic-mte2',[after],inverses[tile],x11,
        direct950?solve950Path:assemblyPath,direct950?35:108,0,0,128,64,64);
      return direct950 ? end : rows('assembly-x22-load-'+tile,tile+' · X22 GM → L1','aic-mte2',[end],inverses[tile],x22,
        assemblyPath,108,(32*64+32)*2,0,128,64,64);
    }
    function coupling(item,pass,dependency) {
      const {tile,ch,left,x11,x22}=item,index=pass*2+ch;
      const la=version(`coupling-a-${tile}-p${pass}`,'inverse16','aic-l0-a',tile,{offsetBytes:index*2*KiB,layout:'ZZ'});
      const lb=version(`coupling-b-${tile}-p${pass}`,'inverse16','aic-l0-b',tile,{offsetBytes:index*2*KiB,layout:'ZN'});
      const cf=version(`coupling-c-${tile}-p${pass}`,'product32','aic-l0-c',tile,{offsetBytes:index*4*KiB,layout:'NZ'});
      const leftVersion=pass?x22:left, rightVersion=pass?item.intermediate:x11;
      let end=dependency;
      if(pass&&direct950) {
        end=rows('assembly-x22-load-'+tile,tile+' · X22 GM → L1','aic-mte2',[end],inverses[tile],x22,
          solve950Path,45,(32*64+32)*2,0,128,64,64);
        const pL1=version(`coupling-p-reload-${tile}`,'product16','aic-l1-b',tile,{offsetBytes:ch*4*KiB,layout:'NZ'});
        end=rows(`coupling-p-reload-${tile}`,`${tile} · GM P16(X21临时值) → L1`,'aic-mte2',[end],item.intermediate,pL1,
          solve950Path,46,0,0,128,64,64);
        item.intermediateL1=pL1;
      }
      end=transfer(`coupling-a-load-${tile}-p${pass}`,`${tile} · coupling pass${pass+1} A L1 → L0A`,'aic-mte1',[end],leftVersion,la,
        evidence(direct950?solve950Path:assemblyPath,direct950?(pass?48:37):(pass?34:38),direct950?'LoadNz 装入 L0A':'LoadData 装入 L0A'));
      end=transfer(`coupling-b-load-${tile}-p${pass}`,`${tile} · coupling pass${pass+1} B L1 → L0B`,'aic-mte1',[end],
        pass&&direct950?item.intermediateL1:rightVersion,lb,evidence(direct950?solve950Path:assemblyPath,direct950?(pass?48:37):(pass?49:44),
          direct950?'LoadTransposeNz 装入 L0B':'LoadDataWithTranspose 装入 L0B'));
      end=compute(`coupling-mmad-${tile}-p${pass}`,`${tile} · ${pass?'X21=X22 @ P16':'P32=Lneg21 @ X11'}`,'aic',[end],
        [ref(la),ref(lb)],[ref(cf)],evidence(direct950?solve950Path:assemblyPath,direct950?(pass?50:39):60,'32×32×32 MMAD，Lneg已吸收负号'),230,
        {metadata:{stage:'solve',operation:'coupling-mmad',tile,pass,formula:pass?'X22 @ P16':'Lneg21 @ X11',shape:[32,32,32]}});
      if(!pass) {
        if(direct950) {
          const A16slot=b.versions.get(inverses[tile]).slot;
          item.intermediate=version(`coupling-p16-gm-${tile}`,'product16',A16slot,tile,
            {offsetBytes:32*64*2,shape:[32,64],layout:'X21临时视图，stride64；只有前32列有效'});
          end=quantize(`coupling-round-${tile}-p0`,`${tile} · P32 → BF16 GM X21临时区`,[end],cf,item.intermediate,null,
            Array.from({length:32},(_,r)=>ref(item.intermediate,r*128,64)),solve950Path,43,{rounding:'F322BF16',intermediate:'gm'});
        }else {
          item.intermediate=version(`coupling-p16-l1-${tile}`,'product16','aic-l1-a',tile,{offsetBytes:8*KiB+ch*2*KiB,layout:'NZ'});
          end=quantize(`coupling-round-${tile}-p0`,`${tile} · P32 → BF16 L1 P16`,[end],cf,item.intermediate,null,null,assemblyPath,68,
            {rounding:'F322BF16',intermediate:'l1'});
        }
      } else item.finalAccumulator=cf;
      return end;
    }
    function storeFinal({tile,finalAccumulator}, after) {
      return quantize(`coupling-round-${tile}-p1`,`${tile} · X21 FP32 → BF16 GM A16`,[after],finalAccumulator,inverses[tile],null,
        Array.from({length:32},(_,r)=>ref(inverses[tile],(32+r)*128,64)),direct950?solve950Path:assemblyPath,direct950?52:132,
        {rounding:'F322BF16',completesInverse:true});
    }
    if(direct950) {
      for(const item of assemblyValues) {
        previous=loadDiagonals(item,loadNeg(item,previous));
        previous=coupling(item,0,previous);
        previous=coupling(item,1,previous);
        previous=storeFinal(item,previous);
      }
    } else {
      for(const item of assemblyValues) previous=loadNeg(item,previous);
      for(const item of assemblyValues) previous=loadDiagonals(item,previous);
      for(let pass=0;pass<2;pass++) for(const item of assemblyValues) previous=coupling(item,pass,previous);
      for(const item of assemblyValues) previous=storeFinal(item,previous);
    }
    previous=sync(`fused-assembly-done-g${group}`,`fused block${group} · A16完整 / assembly TPipe排空`,[previous],
      evidence(fusedPath,10,'assembly完成后，同一fused launch进入WU；保留GM BF16边界'));
    const assemblyVersions=spec.versions.filter(v=>v.tile&&tiles.includes(v.tile)&&/^(assembly-|coupling-)/.test(v.id)).map(v=>v.id);
    previous=release(`assembly-retire-g${group}`,`fused block${group} · assembly staging结束`,[previous],assemblyVersions,
      evidence(fusedPath,3,'Scoped TPipe生命周期排空后复用片上资源'));

    const invL1=[];
    for(const [ch,tile] of tiles.entries()) {
      invL1[ch]=version(`wu-inverse-${tile}`,'A16','aic-l1-a',tile,{offsetBytes:ch*8*KiB,layout:'NZ'});
      previous=transfer(`wu-inverse-load-${tile}`,`${tile} · 完整A16 GM → L1（两pass共用）`,'aic-mte2',[previous],inverses[tile],invL1[ch],
        evidence(cubePath,52,'A16在L1保留；W/U之间不重复从GM加载'));
      outputs[tile]={W:b.boundaryOutput(`${tile}.W`,gm(`W-${tile}`,'W',tile)),U:b.boundaryOutput(`${tile}.U`,gm(`U-${tile}`,'U',tile))};
    }
    const wuVersions=[];
    for(let pass=0;pass<2;pass++) {
      const rhs=[];
      for(const [ch,tile] of tiles.entries()) {
        rhs[ch]=version(`wu-rhs-${tile}-p${pass}`,pass?'Rv':'Rk','aic-l1-b',tile,{offsetBytes:ch*16*KiB,layout:'NZ'});
        previous=transfer(`wu-rhs-load-${tile}-p${pass}`,`${tile} · ${pass?'Rv':'Rk'} GM → L1 预取`,'aic-mte2',[previous],
          pass?inputs[tile].rv:inputs[tile].rk,rhs[ch],evidence(cubePath,67,'每pass提前发出所有当前block的RHS装载'));
        wuVersions.push(rhs[ch]);
      }
      for(const [ch,tile] of tiles.entries()) {
        const index=pass*2+ch;
        const la=version(`wu-a-${tile}-p${pass}`,'A16','aic-l0-a',tile,{offsetBytes:index*8*KiB,layout:'ZZ'});
        const lb=version(`wu-b-${tile}-p${pass}`,pass?'Rv':'Rk','aic-l0-b',tile,{offsetBytes:index*16*KiB,layout:'ZN'});
        const cf=version(`wu-c-${tile}-p${pass}`,pass?'U':'W32','aic-l0-c',tile,{offsetBytes:index*32*KiB,layout:'NZ'});
        previous=transfer(`wu-a-load-${tile}-p${pass}`,`${tile} · A16 L1 → L0A`,'aic-mte1',[previous],invL1[ch],la,
          evidence(cubePath,direct950?89:93,'A16 NZ→L0A，复用L1值'));
        previous=transfer(`wu-b-load-${tile}-p${pass}`,`${tile} · RHS L1 → L0B`,'aic-mte1',[previous],rhs[ch],lb,
          evidence(cubePath,101,'LoadDataWithTranspose RHS'));
        previous=compute(`wu-mmad-${tile}-p${pass}`,`${tile} · ${pass?'U=X @ Rv':'W32=X @ Rk'} · 64×128×64`,'aic',[previous],
          [ref(la),ref(lb)],[ref(cf)],evidence(cubePath,106,'一次完整64×128×64 MMAD，不按输出半片虚构新计算'),330,
          {metadata:{stage:'solve',operation:'wu-mmad',tile,pass,formula:pass?'X @ Rv':'X @ Rk',shape:[64,128,64]}});
        if(!pass)for(let half=0;half<2;half++) {
          previous=quantize(`wu-W-store-${tile}-half${half}`,`${tile} · W value[${half*64}:${half*64+64}] FIXPIPE BF16`,[previous],cf,outputs[tile].W,
            Array.from({length:64},(_,r)=>Array.from({length:4},(_,nb)=>ref(cf,(half*4+nb)*4096+r*64,64))).flat(),
            Array.from({length:64},(_,r)=>ref(outputs[tile].W,r*256+half*128,128)),cubePath,113,
            {rounding:'F322BF16',valueRange:[half*64,half*64+64]});
        }else for(let half=0;half<2;half++)for(let row=0;row<64;row++) {
          // CO1 is [N/16,M,16], while GM is ND. A 64-column row half
          // gathers four 16-column NZ blocks into one contiguous ND range.
          const id=`wu-U-store-${tile}-half${half}-r${row}`;
          previous=b.event(`${id}-p0`,`${tile} · U FP32 value[${half*64}:${half*64+64}] row${row}`,'transfer','fixpipe',[previous],
            Array.from({length:4},(_,nb)=>ref(cf,(half*4+nb)*4096+row*64,64)),
            [ref(outputs[tile].U,row*512+half*256,256)],
            evidence(cubePath,116,'Fixpipe NoQuant；真实CO1 NZ [N/16,M,16]四段64B读，连续ND半行写回'),8,
            {route:{from:'l0c',to:'gm',label:'FIXPIPE · NoQuant · NZ→ND'},
              metadata:{stage:'solve',packetBytes:256,packetOffsetBytes:0,group:id,valueRange:[half*64,half*64+64],sourceLayout:'CO1 NZ [N/16,M,16]'}});
        }
        wuVersions.push(la,lb,cf);
      }
    }
    previousBlock=release(`fused-block-done-g${group}`,`fused block${group} · W/U写回与TPipe排空`,[previous],[...invL1,...wuVersions],
      evidence(fusedPath,11,'WU完成；下一block的逻辑槽才可复用'));
  }
  const stageDone=sync('solve-stage-join','caller stream join · W/U全部可供K2消费',[previousBlock],
    [source(fusedPath,11,'全部fused W/U工作已结束'),boundaryNote]);
  b.checkpoint('coupling · 负号已由Lneg吸收','coupling-mmad-h0c0-p0','middle');
  b.checkpoint(direct950?'P16 经 GM 重载':'P16 留在 L1','coupling-round-h0c0-p0','end');
  b.checkpoint('W · BF16 / U · FP32','wu-mmad-h0c0-p1','middle');
  b.checkpoint('Solve / WU 汇合',stageDone,'end');
  spec.metadata.wideUbReservedBytes=ubCursor;
  return b.finish();
}

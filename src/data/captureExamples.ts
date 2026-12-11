import gdn2Profile from '../../examples/gdn2/profile.json?raw';
import tileLangProfile from '../../examples/tilelang_flash_attention/profiles/profile.json?raw';

export const captureExamples = [
  {
    id: 'sim_full',
    label: 'CAModel + 编译表（演示程序）',
    description: '结合 CAModel 指令区间、IR 行号和 PlanMemory 回放矩阵与向量计算。',
  },
  {
    id: 'gdn2',
    label: 'GDN2 · A3 Triton',
    description: '从 GDN2 的 Triton 实现采集，包含八个阶段的指令、源码映射和片上存储回放。',
    profileJson: gdn2Profile,
  },
  {
    id: 'tilelang',
    label: 'TileLang · 950 Flash Attention',
    description: '从 TileLang Flash Attention 实现采集真机访存地址，可回放片上槽位和 VF 访存。',
    profileJson: tileLangProfile,
  },
] as const;

export type CaptureExample = typeof captureExamples[number];

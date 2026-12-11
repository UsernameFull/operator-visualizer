import {createRoot} from 'react-dom/client';
import App from './App.tsx';
import { importCapture } from './data/importBundle';
import './index.css';

const root = createRoot(document.getElementById('root')!);
async function loadViewer() {
  const url = new URL(location.href);
  if (url.searchParams.has('stage')) {
    url.searchParams.delete('stage');
    history.replaceState(history.state, '', url);
  }
  const capture = document.querySelector<HTMLMetaElement>('meta[name="capture-package"]');
  const demo = !capture && import.meta.env.VITE_CAMODEL_REPLAY_CYCLE;
  const cycle = url.searchParams.get('cycle') ?? demo;
  const replay = {initialCycle: cycle && /^\d+$/.test(cycle) && Number.isSafeInteger(Number(cycle)) ? Number(cycle) : undefined,
    initialChipView: url.searchParams.get('view') === 'chip'};
  if (!capture) {
    root.render(<App {...replay} initialSource={demo ? 'sim_full' : 'custom'} />);
    return;
  }
  const response = await fetch(capture.content);
  if (!response.ok) throw new Error(`${capture.content} (HTTP ${response.status})`);
  root.render(<App {...replay} initialCapture={importCapture(await response.json(), '')} />);
}
loadViewer().catch(error => root.render(<p role="alert">采集数据加载失败 · {String(error.message ?? error)}</p>));

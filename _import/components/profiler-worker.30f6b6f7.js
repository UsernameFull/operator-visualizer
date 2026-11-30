import {importProfiler, MAX_EVENTS, MAX_INPUT_BYTES} from "./profiler-import.2165f8ba.js";

if (typeof self !== 'undefined' && typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  self.addEventListener('message', async ({data: {file, text, format}}) => {
    try {
      let textBytes;
      if (file) {
        if (file.size > MAX_INPUT_BYTES) throw new Error('文件超过 20 MiB，请先裁剪目标 step 或时间范围');
        text = await file.text();
      } else {
        if (text.length > MAX_INPUT_BYTES || (textBytes = new TextEncoder().encode(text).byteLength) > MAX_INPUT_BYTES) {
          throw new Error('文本超过 20 MiB，请先裁剪目标 step 或时间范围');
        }
        if (!text.trim()) throw new Error('请先粘贴 CSV 或 JSON 文本');
      }
      const metadata = file ? {fileName: file.name, fileBytes: file.size}
        : {sourceType: 'pasted', fileName: '粘贴文本', textBytes};
      const profile = importProfiler(text, {format, limit: MAX_EVENTS, warningLimit: 20, labelLimit: 160,
        metadata: {...metadata, executionModelAssociation: null, tensorEvidence: 'none'}});
      // A file with malformed data in every candidate interval is a failed import.
      if (!profile.events.length && profile.warnings.length) throw new Error(profile.warnings[0]);
      self.postMessage({profile});
    } catch (error) {
      self.postMessage({error: error.message});
    }
  });
}

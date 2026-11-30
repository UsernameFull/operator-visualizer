import {ensureHardware} from "./hardware-model.e6a38462.js";

/** Each view owns its in-flight requests. Reuse small, successfully read attachments. */
export function executionAttachments(attachments) {
  const cache = new Map();

  async function read(key, signal, validate, retain = true) {
    try {
      if (signal?.aborted) throw signal.reason;
      if (cache.has(key)) return cache.get(key);
      if (!Object.hasOwn(attachments, key)) throw new Error('Missing attachment entry');
      const url = await attachments[key]().url();
      const response = await fetch(url, {signal});
      if (!response.ok) throw new Error(`HTTP ${response.status} ${response.statusText} (${url})`);
      const value = validate(await response.json());
      if (signal?.aborted) throw signal.reason;
      if (retain) cache.set(key, value);
      return value;
    } catch (error) {
      if (signal?.aborted) {
        console.debug(`Attachment cancelled: ${key}`, signal.reason);
        throw signal.reason;
      }
      throw new Error(`${key}: ${error.message}`, {cause: error});
    }
  }

  return {
    hardware: (id, signal) => read('hardware/' + id, signal, value => {
      if (value?.id !== id) throw new Error(`Expected hardware ${id}`);
      return ensureHardware(value);
    }),
    spec: ({id, hardware, stage}, signal) => read('executions/' + id, signal, value => {
      if (value?.id !== id || value.hardware !== hardware || value.kind !== 'execution') {
        throw new Error(`Expected execution ${id} on ${hardware}`);
      }
      if (stage !== undefined && value.metadata?.stage !== stage) throw new Error(`Expected stage ${stage}`);
      return value;
    }, false), // Large plans use the browser's HTTP cache and can be collected after switching.
    async source(id, path, line, signal) {
      const {entries} = await read('sources/' + id, signal, value => {
        if (value?.version !== 1 || !value.entries || Array.isArray(value.entries) || typeof value.entries !== 'object') {
          throw new Error('Invalid source excerpt attachment');
        }
        return value;
      });
      const key = path + ':' + line;
      const source = entries[key];
      if (!source || source.path !== path || source.line !== line || source.status !== 'verified' ||
          !Number.isInteger(source.startLine) || source.startLine > line || !Number.isInteger(source.endLine) ||
          source.endLine < line || typeof source.text !== 'string' || !/^[a-f0-9]{64}$/.test(source.sha256)) {
        throw new Error(`sources/${id}: missing or invalid verified excerpt for ${key}`);
      }
      return source;
    }
  };
}

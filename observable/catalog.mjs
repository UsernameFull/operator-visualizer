/** Literal calls let Observable fingerprint each attachment and load it on demand. */
export function catalogModule(operatorGroups, attachments) {
  const registry = Object.entries(attachments).map(([id, attachment]) =>
    `  ${JSON.stringify(id)}: () => FileAttachment(${JSON.stringify(attachment)})`).join(',\n');
  return 'import {FileAttachment} from "observablehq:stdlib";\n' +
    `export const operatorGroups = ${JSON.stringify(operatorGroups)};\n` +
    `export const attachments = {\n${registry}\n};\n`;
}

export function workspaceModule(project = null) {
  const license = project === null ? '() => FileAttachment("./flashkda-license.txt").url()' : 'undefined';
  return 'import {FileAttachment} from "observablehq:stdlib";\n' +
    `export const project = ${JSON.stringify(project)};\n` +
    `export const flashKdaLicense = ${license};\n`;
}

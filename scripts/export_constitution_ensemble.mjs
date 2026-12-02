import { createRequire } from 'node:module';
import { readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const output = resolve(process.argv[2]);
const scratch = resolve(process.argv[3]);
const resolvePackage = createRequire(resolve(scratch, 'resolve-artifact-runtime.cjs'));
const { SpreadsheetFile, Workbook } = await import(pathToFileURL(resolvePackage.resolve('@oai/artifact-tool')).href);
const tables = JSON.parse(await readFile(resolve(output, 'report_tables.json'), 'utf8'));
const workbook = Workbook.create();

function column(index) {
  return String.fromCharCode(65 + index);
}

const summaryWidths = [148, 250, 158, 360];
for (const [index, table] of tables.entries()) {
  const sheet = workbook.worksheets.add(table.name);
  const width = table.headers.length;
  const last = column(width - 1);
  const header = sheet.getRange(`A1:${last}1`);
  header.values = [table.headers];
  header.format.fill = '#173650';
  header.format.font = { name: 'Microsoft JhengHei', bold: true, color: '#FFFFFF', size: 10 };
  header.format.rowHeight = 24;
  for (let start = 0; start < table.rows.length; start += 1500) {
    const batch = table.rows.slice(start, start + 1500);
    sheet.getRange(`A${start + 2}:${last}${start + batch.length + 1}`).values = batch;
  }
  for (const pos of table.percent_columns) {
    const letter = column(pos);
    sheet.getRange(`${letter}2:${letter}${table.rows.length + 1}`).setNumberFormat('0.00%');
  }
  for (const [pos, name] of table.headers.entries()) {
    const letter = column(pos);
    const maxLength = Math.max(name.length, ...table.rows.slice(0, 200).map(row =>
      typeof row[pos] === 'string' ? row[pos].length : 0));
    const size = index === 0 ? summaryWidths[pos] : Math.min(520, Math.max(94, maxLength * 9 + 28));
    sheet.getRange(`${letter}:${letter}`).format.columnWidthPx = size;
  }
  sheet.freezePanes.freezeRows(1);
  if (index === 0) {
    sheet.showGridLines = false;
    const body = sheet.getRange(`A2:D${table.rows.length + 1}`);
    body.format.rowHeight = 23;
    body.format.font = { name: 'Microsoft JhengHei', color: '#173650', size: 10 };
    sheet.getRange(`C2:C${table.rows.length + 1}`).format.font = {
      name: 'Microsoft JhengHei', color: '#005D60', bold: true, size: 10,
    };
  }
}

workbook.recalculate();
const preview = await workbook.render({
  sheetName: tables[0].name, range: `A1:D${tables[0].rows.length + 1}`, scale: 1, format: 'png',
});
await writeFile(resolve(output, 'report_preview.png'), new Uint8Array(await preview.arrayBuffer()));
const staging = resolve(output, 'DL_result.staging.xlsx');
const target = resolve(output, 'DL_result.xlsx');
await (await SpreadsheetFile.exportXlsx(workbook)).save(staging);
await rename(staging, target);
await unlink(staging + '.inspect.ndjson').catch(error => { if (error.code !== 'ENOENT') throw error; });
console.log(target);

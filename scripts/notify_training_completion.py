"""Wait for a Windows experiment wrapper and notify the desktop with its validated results."""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
from statistics import mean
from zipfile import BadZipFile, ZipFile


def wait_for_exit(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x101000, False, pid)  # SYNCHRONIZE and PROCESS_QUERY_LIMITED_INFORMATION.
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        print(f'Watching experiment wrapper PID {pid} through training, evaluation and export.', flush=True)
        if kernel.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value
    finally:
        kernel.CloseHandle(handle)


def summary(report, test):
    protocol = report['protocol']
    seeds = [str(value) for value in protocol['seeds']]
    steps = list(range(1, protocol['training']['epochs'] + 1))
    order = [protocol['segmenter'], *report['config']['segmenters']]
    arms = report['arms']
    if set(arms) != {'original', *order}:
        raise ValueError('缺少預期的實驗組別')
    for arm in arms.values():
        if set(arm['runs']) != set(seeds) or any(
            [item['epoch'] for item in run['trace']] != steps for run in arm['runs'].values()
        ):
            raise ValueError('部分組別或 seeds 的 epochs 不完整')
    labels = {'coating_color': '苔色', 'body_color': '舌色', 'fissure': '裂紋', 'toothmark': '齒痕'}
    originals = arms['original']['runs']
    scores = {
        name: {task: mean(arms[name]['runs'][seed]['validation'][task]['macro_f1'] for seed in seeds) for task in labels}
        for name in order
    }
    best = max(order, key=lambda name: mean(scores[name].values()))
    epochs = ', '.join(str(arms[best]['runs'][seed]['epoch']) for seed in seeds)
    rows = [f'{best} 雙視圖  |  平均 Macro-F1 {mean(scores[best].values()):.2%}',
            f'Seeds {", ".join(seeds)} 的最佳 epochs：{epochs}', '']
    for task, label in labels.items():
        original = mean(originals[seed]['validation'][task]['macro_f1'] for seed in seeds)
        rows.append(f'{label}  {scores[best][task]:.2%}  （相對原圖微調 {(scores[best][task] - original)*100:+.2f} 個百分點）')
    rows.append('')
    if test and test['status'] == 'complete':
        rows.append(f'封存 test：{test["locked_arm"]} 已完成配對評估，四項同時提升：'
                    + ('是' if test['all_four_improved'] else '否'))
    elif report['locked_arm']:
        rows.append('封存 test：候選已鎖定，評估尚未完成。')
    else:
        rows.append('四項同時提升的候選：無。封存 test 維持封存。')
    return '\n'.join(rows)


def notification(output, code):
    workbook = output / 'DL_result.xlsx'
    report_path = output / 'development_methods.json'
    if not report_path.exists():
        return '舌象訓練提早結束', f'程序代碼 {code}。結果紀錄尚未產生。', output.parent
    try:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if report['status'] != 'development_complete':
            arm = report.get('active_arm') or '準備階段'
            return '舌象訓練未完成', f'程序代碼 {code}。最後紀錄的階段：{arm}。', output
        test_path = output / 'test_methods.json'
        test = json.loads(test_path.read_text(encoding='utf-8')) if test_path.exists() else None
        body = summary(report, test)
        with ZipFile(workbook) as archive:
            if archive.testzip() is not None:
                raise ValueError('DL_result.xlsx 驗證失敗')
        if code:
            return '舌象分類已跑完，後續程序有錯誤', f'{body}\n\n程序代碼 {code}。', workbook
        return '舌象分類訓練完成', body, workbook
    except (BadZipFile, KeyError, ValueError, OSError) as error:
        return '舌象訓練結果需檢查', f'程序代碼 {code}。{error}', output


def show(title, body, path):
    user = ctypes.WinDLL('user32', use_last_error=True)
    user.MessageBoxW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
    user.MessageBoxW.restype = ctypes.c_int
    target = 'DL_result.xlsx' if path.suffix == '.xlsx' else '結果資料夾'
    answer = user.MessageBoxW(None, f'{body}\n\n開啟{target}？', title, 0x10024)
    if answer == 0:
        raise ctypes.WinError(ctypes.get_last_error())
    if answer == 6:  # IDYES.
        os.startfile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True, help='Wrapper process that also exports the workbook')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    code = wait_for_exit(args.pid)
    title, body, path = notification(args.output.resolve(), code)
    print(title, body, path, sep='\n', flush=True)
    show(title, body, path)


if __name__ == '__main__':
    main()

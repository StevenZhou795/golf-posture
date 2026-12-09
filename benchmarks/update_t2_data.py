"""Audit saved reruns and write the T2 pilot report without model inference."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ['005', '008', '010', 'w03', 'w07']
EVENTS = [f'p{i}' for i in range(1, 11)]
RERUNS = {
    ('YOLO26n', '005'): 'runs/workflows/videos/005',
    ('YOLO26n', 'w07'): 'runs/workflows/videos/w07',
    ('GolfPose joint', '008'): 'runs/golfpose_workflow/videos/008',
    ('GolfPose joint', 'w03'): 'runs/golfpose_workflow/videos/w03',
    ('GolfPose joint', 'w07'): 'runs/golfpose_workflow/videos/w07_20261118_163717_205078',
    ('BlazePose heavy', '010'): 'runs/blazepose_workflow/videos/010_20261118_155236',
    ('BlazePose heavy', 'w03'): 'runs/blazepose_workflow/videos/w03_20261118_160139',
    ('BlazePose heavy', 'w07'): 'runs/blazepose_workflow/videos/w07_20261118_165012',
}
BASES = {
    'YOLO26n': 'runs/workflows/videos',
    'GolfPose joint': 'runs/golfpose_workflow/videos',
    'BlazePose heavy': 'runs/blazepose_workflow/videos',
    'RTMW 2D + SwingTrace': 'rtmw_workflow/outputs',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def clip_of(data):
    return Path((data.get('source') or data.get('video')).replace('\\', '/')).stem


def table(headers, rows):
    return '\n'.join('| ' + ' | '.join(str(v) for v in row) + ' |'
                     for row in [headers, ['---'] * len(headers), *rows])


def link(path, label=None):
    return f'[{label or path}](../{path})'


def main():
    label_path = ROOT / 'benchmarks/p_position_labels.json'
    labels = read(label_path)['clips']
    records = []
    for workflow, base in BASES.items():
        for clip in CLIPS:
            override = RERUNS.get((workflow, clip))
            if override:
                folder = ROOT / override
            else:
                candidates = []
                for path in (ROOT / base).rglob('identified_frames.json'):
                    if workflow.startswith('RTMW'):
                        batch = read(path.parent.parent / 'batch_summary.json')
                        if (batch.get('pose_backend'), batch.get('club_backend')) != ('rtmw-x-2d', 'swingtrace-yolo11m'):
                            continue
                        if read(path.parent / 'run_status.json')['status'] != 'success':
                            continue
                    if clip_of(read(path)) == clip:
                        candidates.append(path)
                folder = max(candidates, key=lambda p: p.stat().st_mtime).parent
            blaze = workflow.startswith('BlazePose')
            summary_path = folder / f'{clip}_{"pose" if blaze else "3d"}.json'
            export_path = folder / 'identified_frames.json'
            summary = read(summary_path) if summary_path.exists() else {}
            export = read(export_path) if export_path.exists() else {}
            positions = (export.get('positions') if blaze else {
                r['position']: r['frame_index'] for r in export.get('frames', [])
            }) or summary.get('positions') or {}
            indices = [positions.get(k) for k in EVENTS]
            count = sum(type(v) is int for v in indices)
            valid = count == 10 and all(a < b for a, b in zip(indices, indices[1:]))
            artifacts = []
            if valid:
                assert export_path.is_file(), folder
                assert clip_of(summary) == clip, folder
                npz = folder / (f'{clip}_pose.npz' if blaze else 'identified_frames.npz')
                with np.load(npz, allow_pickle=False) as data:
                    if blaze:
                        assert len(data['image_2d']) == summary['frames']
                        assert summary['positions'] == positions
                    else:
                        assert data['source_frame_indices'].tolist() == indices
                        assert data['positions'].tolist() == EVENTS
                        assert np.isfinite(data['keypoints_3d']).all()
                source_cap = cv2.VideoCapture(str(ROOT / f'pro_refs/{clip}.mp4'))
                try:
                    source_frames = int(source_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                finally:
                    source_cap.release()
                assert all(0 <= i < source_frames for i in indices)
                for i in range(1, 11):
                    assert (folder / f'P{i}.jpg').is_file()
                video_path = folder / (f'{clip}_blazepose.mp4' if blaze else f'{clip}_3d.avi')
                cap = cv2.VideoCapture(str(video_path))
                try:
                    assert cap.read()[0], video_path
                finally:
                    cap.release()
                artifacts = [relative(export_path), relative(npz), relative(video_path)]
            diagnostics = folder / 'skeleton_diagnostics.json'
            diagnostic = read(diagnostics) if diagnostics.exists() else None
            impact = export.get('impact_assessment')
            status_path = folder / 'run_status.json'
            status = read(status_path) if status_path.exists() else {}
            metrics = []
            for event, (lo, hi) in labels.get(clip, {}).get('labels', {}).items():
                frame = positions.get(event)
                error = max(lo-frame, 0, frame-hi) if type(frame) is int else None
                metrics.append(dict(position=event, label_range=[lo, hi], predicted_frame=frame,
                                    error_frames=error, within_1=error is not None and error <= 1,
                                    within_2=error is not None and error <= 2))
            evidence = summary_path if summary_path.exists() else diagnostics
            records.append(dict(workflow=workflow, clip=clip, folder=relative(folder), rerun=bool(override),
                evidence=relative(evidence), evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
                evidence_modified_utc=datetime.fromtimestamp(evidence.stat().st_mtime, timezone.utc).isoformat(),
                export_complete=valid, prediction_count=count, positions=positions,
                frames=summary.get('frames'), clip_trim=summary.get('clip_trim'),
                phase_detection=summary.get('phase_detection'), skeleton_diagnostics=diagnostic,
                impact_assessment=impact, status=status.get('status'), seconds=status.get('seconds'),
                error=summary.get('error'), metrics=metrics, checked_artifacts=artifacts))
    totals = []
    for workflow in BASES:
        selected = [r for r in records if r['workflow'] == workflow]
        scored = [r for r in selected if r['metrics']]
        events = [m for r in scored for m in r['metrics']]
        errors = [m['error_frames'] for m in events if m['error_frames'] is not None]
        totals.append(dict(workflow=workflow, export_complete=sum(r['export_complete'] for r in selected),
            events_predicted=sum(r['prediction_count'] for r in selected), slots=50,
            labelled_events=len(events), labelled_predictions=sum(m['error_frames'] is not None for m in events),
            pce1_micro=sum(m['within_1'] for m in events)/len(events),
            pce2_micro=sum(m['within_2'] for m in events)/len(events),
            pce1_macro=float(np.mean([np.mean([m['within_1'] for m in r['metrics']]) for r in scored])),
            pce2_macro=float(np.mean([np.mean([m['within_2'] for m in r['metrics']]) for r in scored])),
            median_frames=float(np.median(errors)), p90_frames=float(np.percentile(errors,90)),
            median_ms=None, p90_ms=None, body_pck=None, valid_sequence_rate=None, comparable_e2e=None))
    document = dict(selection_rule='Use the eight specified reruns. For other cells use the newest identified_frames.json by modification time at extraction; exact paths are frozen below. No selection by accuracy.',
        label_source=relative(label_path), label_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest(),
        sample=CLIPS, records=records, totals=totals,
        limitation='Mixed-date development pilot. Completion and prediction-slot counts do not establish GT event coverage, valid sequence accuracy, or full assessment eligibility. Missing predictions are incorrect on existing labelled events. Unlabelled events are excluded from PCE.')
    out = ROOT / 'results'
    (out / 'paper T2 data.json').write_text(json.dumps(document, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines = ['# T2 重跑后数据更新', '',
        '本次按用户完成的八次重跑更新五段视频的四方法试验。其余格采用当前最近修改的 identified_frames.json，逐项路径在下表冻结。此规则用于库存更新，历史配置日期仍存在差异。', '',
        '## 八次重跑验收', '',
        table(['Workflow', '视频', '结果目录', '阶段数', '输出完整'], [
            [r['workflow'],r['clip']+'.mp4',link(r['evidence'],r['folder']),r['prediction_count'],str(r['export_complete']).lower()]
            for r in records if r['rerun']]), '',
        '五次重跑导出了完整十阶段，三次未获得阶段清单。YOLO26n 005 的 skeleton_diagnostics.json 记录 lost_frames=104、longest_gap_frames=90、lost_fraction=0.216；目录尚无对应选帧与坐标包。GolfPose 008 的 clip_trim 为 decoded_frames=322、used_frames=[0,66]；GolfPose w07 的对应值为 53 和 [0,6]，两者 selector=joint_dp_unavailable，positions 均为空。阶段不足保留在统计中，CLI 退出码未留存，以上状态以现有产物判定。', '',
        '## 五段视频结果矩阵', '',
        table(['视频', *BASES.keys()], [[c+'.mp4', *['10/10' if next(r for r in records if r['workflow']==w and r['clip']==c)['export_complete'] else '0/10' for w in BASES]] for c in CLIPS]), '',
        '五段视频均已找到四方法的尝试产物。其中 010.mp4、w03.mp4 均有四方法完整十阶段输出。005、008、w07 的无阶段产物继续计入试验。', '',
        '## T2 当前可计算的开发期结果', '',
        '现有种子标签只覆盖 005 的 P1/P8/P9、008 的 P1/P2、010 的 P2/P5，共三段七事件。w03 和 w07 尚无种子阶段标签。PCE 主列按三段视频各自均值再平均；micro 按七事件直接平均。缺失预测计错误。误差仅对有预测标签计算，并同时列标签预测覆盖。P90 使用 NumPy 默认线性插值。', '',
        table(['Workflow','完整阶段导出/5','预测槽位/50','标签预测/7','PCE@1 macro','PCE@2 macro','PCE@1 micro','PCE@2 micro','Median/P90 frames（有预测）'],[
            [t['workflow'],f"{t['export_complete']}/5",f"{t['events_predicted']}/50",f"{t['labelled_predictions']}/7",
             *[f"{100*t[k]:.2f}%" for k in ('pce1_macro','pce2_macro','pce1_micro','pce2_micro')],
             f"{t['median_frames']:.2f} / {t['p90_frames']:.2f}"] for t in totals]), '',
        '完整阶段导出及预测槽位列描述程序产物覆盖。正式 Event coverage 的可评价分母、Valid sequence rate 的逐阶段正确性仍需人工标签。毫秒误差、Body PCK@0.10、Valid sequence rate、可比 E2E 均保留 NA。七事件开发结果可用于检查评估逻辑，论文总体排名有待完整统一实验。', '',
        '## 七事件逐项核算', '',
        table(['Workflow','视频','position','label_range','predicted_frame','error_frames'],[
            [r['workflow'],r['clip']+'.mp4',m['position'],m['label_range'],m['predicted_frame'] if m['predicted_frame'] is not None else 'NA',m['error_frames'] if m['error_frames'] is not None else 'missing']
            for r in records for m in r['metrics']]), '',
        '## 全部二十格的证据与选帧', '',
        table(['Workflow','视频','原始证据','P1–P10（NA 为空）'],[
            [r['workflow'],r['clip']+'.mp4',link(r['evidence']),', '.join(str(r['positions'].get(e)) if type(r['positions'].get(e)) is int else 'NA' for e in EVENTS)] for r in records]), '',
        '## 仍需补齐', '',
        '- 阶段真值需覆盖五段的可评价位置，并记录不存在及不可观察状态。w03/w07 当前为空，其他三段只有七个种子区间。',
        '- 人体 PCK 需同帧独立人工 12 关节标注及统一关节语义、原始/清理预测口径。',
        '- 毫秒误差需统一源帧时间轴。RTMW 与 BlazePose 有原生 times_ms，跨方法比较需要统一解码映射。',
        '- 三个无阶段结果的 CLI 退出码、运行命令和统一计时尚缺。保留当前诊断，排查自动裁剪和目标保持后可另建配置重跑。',
        '- 新增八次重跑没有统一 E2E 日志。RTMW 保存的 seconds 不含共享初始化，保留历史参考值，正式计时需同一边界和重复测量。',
        '- 混合日期历史试验需记录配置版本，正式同配置比较可另行执行并保留当前失败记录。', '',
        '原始字段、全部诊断、精确来源路径及输入摘要保存在 ' + link('results/paper T2 data.json','paper T2 data.json') + '。', '']
    (out / 'paper T2 data.md').write_text('\n'.join(lines), encoding='utf-8')
    assert len(records) == 20 and sum(r['rerun'] for r in records) == 8
    assert sum(r['export_complete'] for r in records if r['rerun']) == 5
    assert all(t['labelled_events'] == 7 for t in totals)
    print(json.dumps(totals, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

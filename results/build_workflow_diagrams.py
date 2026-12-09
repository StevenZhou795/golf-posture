"""Build offline SVG/PNG diagrams, Mermaid sources, and source-linked documentation.

Run from any directory: python results/build_workflow_diagrams.py
Only reads source code; never imports the inference packages or model weights.
"""
from pathlib import Path
import ast
import hashlib
import html
import json
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'workflow_diagrams'
OUT.mkdir(exist_ok=True)
G = 'golf_workflows/'
B = 'blazepose_workflow/'
R = 'rtmw_workflow/'
GRAPHS = []


class Graph:
    def __init__(self, key, title, subtitle):
        self.key, self.title, self.subtitle = key, title, subtitle
        self.nodes, self.edges = [], []
        GRAPHS.append(self)

    def n(self, id, row, lane, kind, title, lines, source=None):
        self.nodes.append(dict(id=id, row=row, lane=lane, kind=kind,
                               title=title, lines=lines, source=source))
        return id

    def e(self, a, b, label='', dashed=False):
        self.edges.append(dict(a=a, b=b, label=label, dashed=dashed))

    def chain(self, *ids):
        for a, b in zip(ids, ids[1:]):
            self.e(a, b)


def tail(d, row, upstream, rtmw=False):
    """Visible shared tail in each relevant workflow; expanded in shared_core."""
    entries = [
        ('adapt', 'project', 'swing_for_lifter + trailing_absence', ['22 -> 19 points if required; trim absent outro', 'Keep points / valid / filled distinct'], G+'golf_pose_3d.py#swing_for_lifter'),
        ('prepare', 'project', 'Prepare body and club trajectories', ['smooth_keypoints; prepare_club_inputs', 'Infer view and handedness from 2D observations'], G+'golf_pose_3d.py#process'),
        ('track', 'project', 'track_club -> apply_track', ['Hands-anchored rigid-rod Kalman / RTS tracking', 'Accepted / rejected / swapped / inferred states'], G+'club_tracking.py#track_club'),
        ('anchors', 'project', 'detect_refined_phases', ['P1 address, P4 reversal / wrist top, P7 return', 'Build bounded impact search and finish window'], G+'swing_phases.py#detect_refined_phases'),
        ('contact', 'project', 'track_ball / ball_presence / contact_frame', ['Independent image evidence corrects P7 BEFORE lift', 'Observed candidate / bracket / fallback'], G+'golf_pose_3d.py#contact_frame'),
        ('quality', 'gate', 'Coverage and skeleton gates', ['ClipCoverageError for missing early swing', 'check_skeleton; reject long core-body gaps'], G+'golf_pose_3d.py#check_skeleton'),
        ('canvas', 'project', 'golf_canvas', ['Filled pixel tracks -> 1280 x 720 virtual canvas', 'Center / height scale -> normalized [T,19,2]'], G+'golf_pose_3d.py#golf_canvas'),
        ('lift', 'model', 'MixSTE2 17+2 / lift_sequence', ['243-frame windows; mirror inference and averaging', 'Blend overlapping windows; root-relative [W,19,3]'], G+'golf_pose_3d.py#lift_sequence'),
        ('refine', 'project', 'refine_club_3d', ['Constrained club geometry; optional marker length', 'Outside lifted interval remains NaN'], G+'club_refinement.py#refine_club_3d'),
        ('select', 'project', 'Ordered P1-P10 selection', ['Rule candidates + ground_roll + select_positions', 'Joint DP; confidence / sources / subframe estimates'], G+'position_selection.py#select_positions'),
        ('render', 'project', 'render_video + save_position_stills', ['Source frames, 3D panels, P7 contact bracket', 'Overlay saved observations; preserve approximate P7'], G+'golf_pose_3d.py#render_video'),
        ('arrays', 'data', 'Full sequence artifacts', ['*_3d.npz: raw/tracked, valid, filled, normalized, 3D', '*_3d.json: phases, provenance, quality, proxy states'], G+'golf_pose_3d.py#process'),
        ('export', 'gate', 'export_identified_frames + assess_impact', ['Ten distinct increasing indices; finite poses', 'Contact evidence controls P7 scoring eligibility'], G+'cli.py#export_identified_frames'),
    ]
    prev = upstream
    for i, (id, kind, title, lines, source) in enumerate(entries):
        d.n(id, row+i, 1, kind, title, lines, source)
        d.e(prev, id)
        prev = id
    d.n('ball', row+3, 2, 'model', 'Ball image evidence branch', ['YOLOE golf-ball location / optional manual spot', 'Source frames, ball disappearance, club proximity'], G+'golf_pose_3d.py#track_ball')
    d.e('ball', 'contact', 'pixels + presence')
    d.n('angles', row+1, 0, 'project', 'Shaft angle measurements' if not rtmw else 'Explicitly empty angle measurements',
        ['Weak pair -> image streak / optional segmentation', 'Used as angular measurements; not point labels'] if not rtmw else
        ['({}, method=swingtrace_box_centres_only)', 'No segmentation / ViTPose angular recovery'],
        G+'club_measurements.py#shaft_angle_measurements' if not rtmw else R+'cli.py#run_video')
    d.e('angles', 'track', 'optional angle evidence' if not rtmw else 'empty measurement map')
    d.n('fail', row+5, 0, 'missing', 'Reject / diagnostic path', ['Missing start or excessive skeleton loss', 'No valid complete ten-event bundle'], G+'golf_pose_3d.py#process')
    d.e('quality', 'fail', 'fail', True)
    d.n('selected', row+13, 1, 'data', 'Selected-frame bundle', ['identified_frames.npz/json; P1.jpg ... P10.jpg', 'source indices; 3D; validity; impact_assessment'], G+'cli.py#export_identified_frames')
    d.e('export', 'selected', 'pass')
    if rtmw:
        d.n('enrich', row+14, 1, 'project', 'report.export + frame_evidence', ['Attach times_ms, per-event evidence and downswing', 'Reject uncorroborated wrist-only full-swing fallback'], R+'report.py#export')
        d.e('selected', 'enrich')
        d.n('evidence', row+15, 1, 'data', 'RTMW export artifacts', ['frame_evidence.json; downswing_criteria.json', 'ten_frames.jpg; rtmw_2d.mp4; label_comparison.json'], R+'report.py#export')
        d.e('enrich', 'evidence')
        d.n('batch', row+16, 1, 'project', 'CLI status + artifact audit', ['run_status.json; batch_summary.json; validation.json', 'Batch records each failure and continues'], R+'cli.py#main')
        d.e('evidence', 'batch')
        d.e('fail', 'batch', 'failure record', True)
        d.n('score_note', row+14, 2, 'optional', 'Downstream comparison: not auto-run', ['RTMW CLI has no references / score command', 'Saved bundles may be explicitly consumed separately'], R+'cli.py#main')
        d.e('selected', 'score_note', 'optional external use', True)
    else:
        d.n('publish', row+14, 1, 'project', 'Publish completed video manifest', ['workflow.json + workflow-local latest_video.json', 'Publish only after valid bundle export'], G+'cli.py#video')
        d.e('selected', 'publish')
        d.n('score_note', row+14, 2, 'optional', 'Separate score command', ['Load saved bundle + same-workflow references', '14 angle similarities; see references_scoring'], G+'cli.py#score')
        d.e('selected', 'score_note', 'optional; not video inference', True)


d = Graph('01_yolo26n', 'YOLO26n workflow: calls and data flow', 'Default public video path; shared tail shown explicitly; see 05 for its branches.')
d.n('entry',0,1,'project','workflow.py -> cli.main -> video',['python workflow.py video VIDEO','Fresh inference; refinement on unless disabled'],G+'cli.py#video')
d.n('source',1,1,'data','Source video + configuration',['Frames in original pixels; nominal FPS / source index','Manual ROI / reviewed positions are optional inputs'])
d.n('roi',2,1,'project','auto_golfer_roi',['Sample frames using YOLO26n; establish initial ROI','Manual --golfer-box overrides automatic ROI'],G+'golfer_roi.py#auto_golfer_roi')
d.n('det',3,1,'model','OfficialClubDetector: YOLOX 2-class',['golfpose_detector_2cls_yolox_s.pth','person / club boxes; association metadata'],G+'official_yolox.py#OfficialClubDetector')
d.n('identity',4,1,'project','YOLOXBodyPose.predict_frame',['Prior / locked body crop; identity and quality checks','Recovery crops; rejected target does not update lock'],G+'detector_pose.py#YOLOXBodyPose')
d.n('body',5,0,'model','YOLO26n pose inside accepted body crop',['yolo26n-pose.pt; COCO [17,2] + scores','Restore crop coordinates to original image'],G+'detector_pose.py#YOLOXBodyPose')
d.n('club',5,2,'model','ClubViTPose in associated club crop',['golfpose_club_ViTPose_huge.pth; 5 club points','Fallback golfer crop / coarse-to-fine recovery'],G+'golf_pose_3d.py#detect_2d')
d.n('map',6,0,'project','coco_to_golfpose',['COCO17 -> GolfPose17; derived root/spine/head','Per-joint valid mask and directly mapped scores'],G+'golf_pose_3d.py#coco_to_golfpose')
d.n('retry',6,2,'project','ShaftPredictor recrop retry',['Weak shaft/hosel -> predict crop near current hands','Keep retry only if minimum pair confidence improves'],G+'golf_pose_3d.py#detect_2d')
d.n('join',7,1,'data','detect_2d returns Swing2D',['points [T,22,2]; valid [T,22]; filled; boxes','body + club scores; wrist_y; detector / retry details'],G+'golf_pose_3d.py#detect_2d')
d.chain('entry','source','roi','det','identity','body','map','join')
d.e('det','club','club boxes');d.chain('club','retry','join');d.e('identity','club','same golfer association')
tail(d,8,'join')

d = Graph('02_golfpose_joint', 'GolfPose joint workflow: calls and data flow', 'Joint 22-point inference differs from the separate-body / separate-club workflow.')
d.n('entry',0,1,'project','golfpose_workflow.cli.main -> shared.video',['python -m golfpose_workflow --video VIDEO','Backend=golfer-vitpose-huge; lifter=17+2'], 'golfpose_workflow/cli.py#main')
d.n('source',1,1,'data','Source video + workflow-local paths',['runs/golfpose_workflow; separate latest pointers','No --from-run in this public entry'])
d.n('roi',2,1,'project','Initial golfer ROI',['YOLO26n sampled ROI or explicit --golfer-box','YOLO26n may also supply conditional body fusion'],G+'golfer_roi.py#auto_golfer_roi')
d.n('det',3,1,'model','YOLOX 1-class golfer-with-club detector',['golfpose_detector_1cls_yolox_s.pth','Previous / initial ROI if current detector misses'],G+'golfer_vitpose.py#GolferViTPose')
d.n('joint',4,1,'model','GolferViTPose.predict_frame / infer_crop',['golfpose_golfer_ViTPose_huge.pth','Joint 17-body + 5-club points; original image pixels'],G+'golfer_vitpose.py#GolferViTPose')
d.n('recover',5,1,'project','recover_body',['Incomplete skeleton -> last body / initial ROI retry','No full-image reference-panel fallback in video mode'],G+'golfer_vitpose.py#GolferViTPose')
d.n('fusion',6,0,'optional','fuse_body: conditional YOLO26n recovery',['Directly mapped body joints only; ViTPose < 0.3','Replace only when YOLO >= 0.5; --no-body-fusion'],G+'golfer_vitpose.py#GolferViTPose')
d.n('club',6,2,'project','refine_club + ShaftPredictor',['Weak club pair -> retry predicted shaft crop','Reuse joint model; track recrop and fused provenance'],G+'golfer_vitpose.py#GolferViTPose')
d.n('join',7,1,'data','GolferViTPose.detect_sequence -> Swing2D',['points [T,22,2]; flags; fill_gaps; confidence','detector_details; body_fusion; predicted_shaft_crops'],G+'golfer_vitpose.py#GolferViTPose')
d.chain('entry','source','roi','det','joint','recover')
d.e('recover','fusion','conditional');d.e('fusion','club','updated body / hands');d.e('recover','club','if no fusion');d.chain('club','join')
tail(d,8,'join')

d = Graph('03_blazepose', 'BlazePose GHUM workflow: calls and data flow', 'Independent body-only pipeline. No YOLOX, club detector, ball-contact gate, or MixSTE.')
for x in [
('entry',0,1,'project','__main__.main -> pipeline.process',['python -m blazepose_workflow video VIDEO','heavy by default; lite / full optional'],B+'__main__.py#main'),
('source',1,1,'data','Video decode and timestamps',['OpenCV POS_MSEC -> next_stamp monotonic repair','Frame index, image size and nominal FPS retained'],B+'inference.py#next_stamp'),
('pass1',2,1,'model','run_pass: PoseLandmarker VIDEO mode',['detect_for_video; at most 3 pose candidates','33 native landmarks -> subset of 23'],B+'inference.py#run_pass'),
('choose',3,1,'project','select_golfer',['Hip-center continuity, extent, centering, prior ROI','Anchor timeout may reset identity preference'],B+'inference.py#select_golfer'),
('roi',4,1,'project','golfer_roi',['Percentile body boxes + margins -> fixed ROI','Skip if too large / invalid; --no-crop disables'],B+'inference.py#golfer_roi'),
('pass2',5,1,'model','run_pass on enlarged ROI',['Second VIDEO-mode pass; original-pixel remapping','Same GHUM world estimates; chosen golfer per frame'],B+'inference.py#run_pass'),
('merge',6,1,'project','detect: merge ROI and first pass',['ROI missing + full frame found -> retain first pass','Otherwise preserve missing / found / source flags'],B+'inference.py#detect'),
('raw',7,1,'data','PoseTrack',['image / world [T,23,5]: xyz, visibility, presence','times_ms [T]; found; candidates; source; crop'],B+'inference.py#PoseTrack'),
('2d',8,0,'project','clean_2d',['Presence >= 0.5; short-gap fill; smooth','image_2d [T,23,2] in original pixels'],B+'pipeline.py#clean_2d'),
('3d',8,2,'project','clean_3d',['Presence gate; fill gaps; normalize_bones; smooth','world_3d [T,23,3]; hip-centered GHUM metres'],B+'pipeline.py#clean_3d'),
('signals',9,1,'project','select_positions -> swing_signals',['Hands height and speed from 2D + times_ms','find_top / find_address; view and handedness'],B+'positions.py#select_positions'),
('p7',10,1,'project','find_impact: body-only P7 proxy',['Lowest hands after top, not detected ball contact','No physical contact confirmation is implemented'],B+'positions.py#find_impact'),
('arm',11,1,'project','arm_elevation + crossing',['GHUM lead-arm angle; P3/P5/P9 at horizontal','P2/P6/P8 use arm-based shaft-parallel proxies'],B+'positions.py#arm_elevation'),
('finish',12,1,'project','_release / _finish / _enforce_order',['P8 release; P10 finish; ordered P1-P10 indices','Per-position source and subframe time estimates'],B+'positions.py#select_positions'),
('save',13,1,'data','Save full arrays on success OR coverage error',['*_pose.npz: image_raw / world_raw / image_2d','world_3d / times_ms / found / candidates'],B+'pipeline.py#process'),
('render',14,1,'project','render_outputs',['Skeleton video and available selected stills','Images are visualization; no scoring command here'],B+'render.py#render_outputs'),
('summary',15,1,'data','*_pose.json',['Cleaning, missingness, detection, source counts','Selection details or error; written file list'],B+'pipeline.py#process'),
('export',16,1,'gate','selection available?',['Yes: identified_frames.json positions + times_ms','No: preserve raw artifacts then re-raise error'],B+'pipeline.py#process'),
('done',17,1,'data','Body-only P1-P10 export',['runs/blazepose_workflow/videos/<stem>_<time>','No identified_frames.npz or public scoring command'],B+'pipeline.py#process'),
('miss',3,0,'missing','No accepted pose candidate',['Store NaN image/world row; found=False','Do not manufacture a detected skeleton'],B+'inference.py#run_pass'),
('skip',5,0,'optional','ROI pass skipped / disabled',['Use full-frame PoseTrack directly','--golfer-box is a selection prior'],B+'inference.py#detect'),
('fail',12,0,'missing','SwingCoverageError',['Missing backswing / follow-through coverage','Catch in process; keep arrays and error summary'],B+'positions.py#SwingCoverageError'),
]: d.n(*x)
d.chain('entry','source','pass1','choose','roi','pass2','merge','raw')
d.e('choose','miss','no candidate',True);d.e('miss','raw','missing rows',True)
d.e('roi','skip','no ROI',True);d.e('skip','raw','first pass',True)
d.e('raw','2d');d.e('raw','3d');d.e('2d','signals');d.e('3d','signals','view / arm geometry')
d.chain('signals','p7','arm','finish','save','render','summary','export','done')
d.e('signals','fail','coverage failure',True);d.e('arm','fail','no follow-through',True);d.e('fail','save','error retained',True)

d = Graph('04_rtmw', 'RTMW 2D + SwingTrace: calls and data flow', 'F1 detail: 133-point storage is separate from the 17-point phase adapter; club inputs are proxies.')
for x in [
('entry',0,1,'project','cli.main -> inputs / resolve_devices',['video or batch; unique stems; fresh output directory','load_components once; record batch status'],R+'cli.py#main'),
('load',1,1,'model','load_components / runtime.load_model',['Official RTMW-X 256x192; strict checkpoint load','YOLOX + YOLO26n ROI + SwingTrace + YOLOE + MixSTE'],R+'cli.py#load_components'),
('roi',2,1,'project','run_video -> auto_golfer_roi',['Sampled YOLO26n ROI / optional manual golfer box','Reset body / club state before each video'],R+'cli.py#run_video'),
('decode',3,1,'project','RTMWBodyPose.predict',['Decode index + POS_MSEC; retain fallback flag','CUDA: precompute Results; CPU: stream on demand'],R+'backend.py#RTMWBodyPose'),
('lock',4,1,'project','YOLOXBodyPose target lock / recovery',['YOLOX person candidates + initial / tracked crop','Quality and identity checks; preserve missing state'],G+'detector_pose.py#YOLOXBodyPose'),
('rtmw',5,1,'model','official.inference -> model.test_step',['Official affine pipeline / SimCC decode / flip test','Restore original-pixel [133,2] + scores'],R+'official.py#inference'),
('adapter',6,1,'project','extract_prediction / body adapter',['Expose first 17 COCO points as Results','YOLO26n does not fill RTMW body joints'],R+'backend.py#RTMWBodyPose'),
('native',6,0,'data','133-point raw storage branch',['wholebody.npz/json: xy, scores, times, fallback','Face / fingers / feet retained for storage and render'],R+'backend.py#RTMWBodyPose'),
('club',7,2,'model','SwingTraceClub.observe',['YOLO11m, 640, FP32, one full-frame call per frame','Raw shaft/head/grip boxes; class 2 raw label = 3'],R+'swingtrace.py#SwingTraceClub'),
('map',7,1,'project','SwingTraceSequence.detect_sequence',['COCO17 -> GolfPose17; collect wrists and person box','Per-frame body adapter joins detector sequence'],R+'swingtrace.py#SwingTraceSequence'),
('associate',8,2,'project','associate',['Wrist / grip anchor, shaft-head geometry, continuity','Missing head -> shaft only; rejected pair stays missing'],R+'swingtrace.py#associate'),
('proxy',9,2,'data','Uncalibrated box-centre proxies',['shaft centre -> shaft; head centre -> hosel','No invented heel/toe or box-corner recovery'],R+'swingtrace.py#SwingTraceClub'),
('join',10,1,'data','Swing2D [T,19,2] + validity / provenance',['17 mapped body + 2 club proxies; fill_gaps','Native boxes remain separately auditable'],R+'swingtrace.py#SwingTraceSequence'),
]: d.n(*x)
d.chain('entry','load','roi','decode','lock','rtmw','adapter','map','join')
d.e('rtmw','native','accepted prediction');d.e('adapter','club','same frame + wrists');d.chain('club','associate','proxy','join')
tail(d,11,'join',True)
d.e('native','enrich','times_ms');d.e('native','evidence','133-point rendering',True)

d = Graph('05_shared_core', 'Shared core: execution order and evidence boundaries', 'Called by YOLO26n, GolfPose joint, and RTMW. This is not the BlazePose pipeline.')
for x in [
('input',0,1,'data','process receives Swing2D-producing backend',['points, valid, filled, boxes, scores, wrist_y','Optional reviewed positions / ball spot / marker length'],G+'golf_pose_3d.py#process'),
('adapt',1,1,'project','swing_for_lifter -> trim_swing',['Match checkpoint joint count; trim absent outro','Keep original decoded length in clip_trim'],G+'golf_pose_3d.py#swing_for_lifter'),
('raw',2,0,'data','Observed / current points + valid mask',['NaN is unavailable; confidences stay explicit','Later tracking may update points and validity'],G+'golf_pose_3d.py#Swing2D'),
('filled',2,1,'project','fill_gaps -> smooth_keypoints',['Interpolation input differs from observations','phase_inputs copied before smoothing'],G+'golf_pose_3d.py#fill_gaps'),
('view',3,1,'project','infer_view / infer_handedness',['Auto from observed 2D geometry or CLI override','Sets lead side for phase and posture geometry'],G+'position_selection.py#infer_view'),
('club',4,1,'project','prepare_club_inputs -> track_club',['Pair confidence + wrist midpoint + optional angles','apply_track; save accepted/rejected/swapped states'],G+'club_tracking.py#track_club'),
('anchors',5,1,'project','detect_refined_phases',['Address P1, top P4, wrist-return P7 seed, finish','Source diagnostics and bounded impact window'],G+'swing_phases.py#detect_refined_phases'),
('review',5,0,'optional','--positions-json override',['Reviewed anchors and later checkpoints reused','Bypasses automatic contact-frame correction'],G+'golf_pose_3d.py#load_reviewed_positions'),
('ball',5,2,'model','track_ball -> ball_presence',['YOLOE / optional manual spot + original frames','Ball-at-rest then gone; not MixSTE predictions'],G+'golf_pose_3d.py#ball_presence'),
('contact',6,1,'project','contact_frame / clubhead_motion',['Observed vs tracked clubhead distances + ball state','Save source-frame bracket; update refined phases'],G+'golf_pose_3d.py#contact_frame'),
('bracket',6,2,'data','P7_contact.jpg + impact_contact',['contact_between; captured flag; validation version','Display frame may be approximate'],G+'golf_pose_3d.py#save_contact_bracket'),
('coverage',7,1,'gate','Late start + skeleton quality',['Missing early swing -> ClipCoverageError','Core loss -> SkeletonQualityError unless overridden'],G+'golf_pose_3d.py#check_skeleton'),
('bad',7,0,'missing','Reject with available diagnostics',['Do not silently create valid ten-frame output','RTMW outer wrapper records failure and continues'],G+'golf_pose_3d.py#process'),
('normalize',8,1,'project','golf_canvas',['Median person center / height; virtual 1280x720','Scale -> normalized lifter input; save transform'],G+'golf_pose_3d.py#golf_canvas'),
('lift',9,1,'model','lift_sequence -> lift_window -> MixSTE2',['Only address-to-finish interval; 243-frame windows','Mirrored TTA; final-frame padding; overlap blending'],G+'golf_pose_3d.py#lift_window'),
('refine',10,1,'project','refine_club_3d',['Save before/after arrays; fit constrained geometry','Optional measured marker length; not new observation'],G+'club_refinement.py#refine_club_3d'),
('rules',11,1,'project','find_checkpoint_frames',['Initial rule candidates from 3D and anchors','Optional reviewed positions bypass auto selection'],G+'golf_pose_3d.py#process'),
('dp',12,1,'project','ground_roll / level_poses / select_positions',['Ordered joint dynamic programming; club-observed mask','Face-on observed 2D cue; lead/trail geometry'],G+'position_selection.py#select_positions'),
('fallback',12,0,'gate','DP result method check',['joint_dp -> replace initial rule candidates','Otherwise retain rule result, including unavailable'],G+'golf_pose_3d.py#process'),
('save',13,1,'data','Render and persist full sequence',['Source stills + 3D panels; _3d.npz/json','raw/tracked / filled / normalized / before-after 3D'],G+'golf_pose_3d.py#process'),
('export',14,1,'gate','export_identified_frames',['Validate P1-P10 distinct, increasing, in range','Selected 3D finite; source images exist'],G+'cli.py#export_identified_frames'),
('eligibility',15,1,'gate','assess_impact',['Reviewed -> eligible; validated captured -> candidate','RTMW/unconfirmed -> false; legacy may be None'],G+'impact_evidence.py#assess_impact'),
('bundle',16,1,'data','identified_frames.npz/json',['Selected poses + source indices + sources','impact_assessment and impact_contact attached'],G+'cli.py#export_identified_frames'),
('score',17,1,'optional','Optional explicit posture comparison',['P7 false -> skip P7, pose_score=None','Other available angles may form partial_pose_score'],G+'compare_standard_frames.py#compare'),
]: d.n(*x)
d.chain('input','adapt','filled','view','club','anchors','contact','coverage','normalize','lift','refine','rules','dp','save','export','eligibility','bundle','score')
d.e('adapt','raw');d.e('raw','club','observations + mask');d.e('anchors','ball','search bounds');d.e('ball','contact','independent evidence');d.e('contact','bracket','before lift')
d.e('review','anchors','manual override',True);d.e('review','rules','fixed positions',True)
d.e('coverage','bad','fail',True);d.e('dp','fallback','method != joint_dp',True);d.e('fallback','save','retain rule positions',True);d.e('bracket','eligibility','contact metadata')

d = Graph('06_references_scoring', 'Reference construction and optional posture scoring', 'Public references / score commands exist for YOLO26n and GolfPose joint; other CLIs do not run these stages.')
for x in [
('entry',0,1,'project','cli.references / cli.score',['workflow.py references / score','golfpose_workflow --reference / --score'],G+'cli.py#references'),
('sheets',1,0,'data','Ten reference JPG sheets',['Exactly one P1-P10 sheet each','Not motion-capture or independent ground truth'],G+'cli.py#references'),
('bundle',1,2,'data','Completed selected video bundle',['identified_frames.npz + matching JSON','Same-workflow folder or explicit --run'],G+'cli.py#load_identified_frames'),
('panels',2,0,'project','crop_panels -> detect_view',['Split face-on / down-the-line / rear panels','Use selected body + club backend'],G+'standard_frames.py#process_sheet'),
('still',3,0,'model','lift_still -> MixSTE2',['Single image repeated to temporal input window','Normalize and lift each panel independently'],G+'standard_frames.py#lift_still'),
('align',4,0,'project','normalize_pose / align_to_anchor / fuse_views',['Mirror / yaw alignment; choose whole FO or DTL body','Rear used for diagnostics; no body-axis splicing'],G+'standard_frames.py#fuse_views'),
('overlay',5,0,'project','build_reference_club_overlay',['Select whole aligned club / confident shaft fallback','Rendering branch; does not replace numerical reference'],G+'standard_frames.py#build_reference_club_overlay'),
('reference',6,0,'data','joints.npz: reference_3d',['Numerical reference is selected whole-body skeleton','reference_3d.jpg + overlay JPG are visualizations'],G+'standard_frames.py#process_sheet'),
('validate_ref',7,0,'gate','validate_reference_set -> publish',['Ten finite 19/22-point references + images','workflow.json; own latest_references.json'],G+'cli.py#validate_reference_set'),
('validate_video',2,2,'gate','load_identified_frames',['Validate joint names, 10 poses, indices and JSON match','No frame reselection and no new model inference'],G+'cli.py#load_identified_frames'),
('impact',3,2,'gate','compare -> assess_impact',['False eligibility skips P7; legacy None is retained','Reviewed candidate is not a physical collision claim'],G+'compare_standard_frames.py#compare'),
('match',8,1,'project','Position-to-position matching',['P1 with P1 ... P10 with P10','Load saved reference_3d, not image pixels'],G+'compare_standard_frames.py#compare'),
('normalize',9,1,'project','normalize_pose + best_yaw',['User and reference normalization; lead-side handling','Yaw-aligned pose used for comparison visualization'],G+'compare_standard_frames.py#compare'),
('angles',10,1,'project','posture_angles -> posture_gap',['14 angle features computed from normalized poses','Per-feature similarity, then available-feature means'],G+'compare_standard_frames.py#posture_angles'),
('partial',11,1,'gate','Complete vs partial assessment',['P7 ineligible: pose_score=None; partial score retained','Similarity has no calibrated pass/fail threshold'],G+'compare_standard_frames.py#compare'),
('save',12,1,'data','score.json + comparison JPGs',['Per-position feature scores, coverage, impact state','workflow.json; own latest_score.json'],G+'cli.py#score'),
]: d.n(*x)
d.e('entry','sheets','references command');d.e('entry','bundle','score command')
d.chain('sheets','panels','still','align','overlay','reference','validate_ref','match')
d.chain('bundle','validate_video','impact','match','normalize','angles','partial','save')


def resolve(ref):
    if not ref:
        return None
    file, _, symbol = ref.partition('#')
    p = ROOT / file
    tree = ast.parse(p.read_text(encoding='utf-8-sig'))
    found = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == symbol]
    if not found:
        raise ValueError(f'Source symbol missing: {ref}')
    n = min(found, key=lambda n: n.lineno)
    calls = sorted({ast.unparse(c.func) for c in ast.walk(n) if isinstance(c, ast.Call)})
    return dict(file=file, symbol=symbol, line=n.lineno, end_line=n.end_lineno,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(), calls=calls)


def build(d):
    from workflow_diagram_layout import render
    return render(d, OUT, resolve)


svgs=[build(d) for d in GRAPHS]
(OUT/'source_audit.json').write_text(json.dumps(dict(date='2026-11-20',method='static source inspection; AST symbol validation; not runtime profiling',graphs=[dict(key=d.key,nodes=d.nodes,edges=d.edges) for d in GRAPHS]),ensure_ascii=False,indent=2),encoding='utf-8')
doc=['# F1：工作流演示图与详细源码审计','',
     '依据 [图表指南 §11.1](../paper%20figures%20and%20tables%20guide.md)；源码关联复核与演示图更新：2026-11-20。', '',
     '**打开 [离线图册 index.html](index.html)**：选择工作流，从上向下阅读，支持缩放、拖拽平移与阶段/注释高亮；所有图片内嵌，无网络依赖。主流程文字26px、注释22px。SVG/PNG采用统一纵向布局，Mermaid源码采用TB方向。', '',
     '按参考图片的内容归类与视觉样式重绘：白底黑色主流程、数据库圆柱、处理矩形、结果平行四边形、检查/分析菱形；蓝色虚线圆角框分别归纳数据与元信息、模型与工具、证据与复核、结果与产物。黑色箭头表示阶段概括顺序，蓝色箭头指向对应说明对象，不表示执行分支。人工复核仅在实际支持的可选输入中注明。详细函数调用、可选/失败路径及全部原始依赖边保留在下方与 source_audit.json；演示图不是逐行运行轨迹或性能 profiler。', '',
     '## 图册与用途','',
     '| 图 | 内容 | 文件 |','| --- | --- | --- |']
for d in GRAPHS:
    doc.append(f'| {d.key} | {d.title} | [SVG]({d.key}.svg) · [PNG]({d.key}.png) · [Mermaid]({d.key}.mmd) |')
doc += ['', '四张主流程图分别归纳输入、自动处理、初步结果、证据检查、后续处理、验证和最终产物；05 展示共享内核，06 展示参考构建与可选评分。BlazePose保留原生GHUM与身体代理语义，RTMW保留框中心代理与外部评分限制，不人为添加统一的人工整理或评分步骤。每个详细源码节点恰好归入一个演示阶段；阶段分组记录在 layout.json 和 source_audit.json。06 中参考构建与已保存视频输入属于不同命令，输入框的合并只表示比较所需数据。', '',
        '## 数据契约与证据边界','',
        '| 层 | 契约与语义 |','| --- | --- |',
        '| 原始图像 | BGR 图像与源帧索引；YOLO/GolfPose 共享阶段多数使用名义 FPS；RTMW 和 BlazePose 另存各自修复后的时间轴，尚非统一 canonical timestamps |',
        '| YOLO26n 前端 | COCO17 身体点映射到 GolfPose17；独立 ClubViTPose 产生五球杆点；检测阶段可为 T×22×2，17+2 提升前裁为 T×19×2 |',
        '| GolfPose 前端 | 一次联合人体/球杆模型产生22点；可做条件身体融合与球杆重裁剪，随后同样裁到19点 |',
        '| RTMW 原生输出 | T×133×2 图像像素点及 T×133 分数；前17点用于适配，面部/手指等完整信息用于保存与渲染，没有接入当前阶段核心判断 |',
        '| RTMW 适配输出 | 映射身体17点 + shaft/head框中心代理两点；对应旧接口 shaft/hosel，并非物理标记；缺失头保留缺失 |',
        '| Swing2D | points、valid、filled、boxes、wrist_y、club_confidence、keypoint_confidence 与检测细节。points 之后可能被 apply_track 修改，不能将所有导出 points 都叫未经处理的原始观测 |',
        '| 插值与跟踪 | filled 为模型可用输入；不等于观测成功；valid、confidence、accepted/rejected 与 club_evidence 应保留；插值不可作为精度真值 |',
        '| MixSTE | 虚拟画布归一化输入 T×19×2；243帧时序窗、镜像平均、默认精修路径重叠融合；输出仅覆盖选定挥杆区间，区间外 NaN |',
        '| 选帧 | P1/P4/P7 首先由2D与图像证据锚定，再提升并联合选其余位置；DP失败保留规则结果，并不保证十帧有效 |',
        '| P7 | 球/离位/近球杆头证据在提升前修正P7；导出和评分时 assess_impact 决定资格；不能从3D骨架推导实际碰撞 |',
        '| BlazePose | 原生33点取23点；image_raw/world_raw 为 T×23×5（xyz,visibility,presence）；image_2d 为 T×23×2，world_3d 为 T×23×3 |',
        '| BlazePose P7 | 顶点后最低手部位置代理，没有球接触检测，也没有和 RTMW 等价的 scoring_eligible 判断 |',
        '| 评分 | 读取保存坐标，与参考同阶段比较；14项角度相似度不是 GT accuracy。P7不合格时完整 pose_score=None，可保留 partial_pose_score |','',
        '## 运行分支与默认条件','',
        '- 图01/02对应公开CLI默认的新推理路径；--no-club-refinement、--no-body-fusion、--no-club-mask、--positions-json 等修改会改变图中的路径。底层 process 的 club_refinement 默认值与公开包装器的默认行为不同。',
        '- YOLOXBodyPose 的目标锁定由 YOLO26n 和 RTMW 复用；GolfPose joint 用自身 previous-box 和 skeleton recovery 实现，不能画成完全相同的身份锁定算法。',
        '- 分割杆身角度恢复在01/02中仅在精修开启且权重存在、未禁用时可用；04明确传入空角度测量以跳过该路径。',
        '- RTMW CUDA身体阶段会预计算并缓存 Results，后续 SwingTraceSequence 回放这些结果；CPU路径按需流式推理。CUDA MixSTE通过 StagedLifter 在提升前迁移设备；阶段并列不表示同时驻留GPU。',
        '- RTMW 的 finally 保存原始人体、球杆及 stage_timing；随后 export / render_wholebody 若失败仍由外层记录失败。batch继续其他视频；validation是产物审计，不是事件正确性GT评估。',
        '- BlazePose失败可能仍有NPZ、渲染和含error的JSON；不能以输出目录存在判断成功。它没有导出和另外三者相同的 identified_frames.npz。',
        '- 仅YOLO26n/GolfPose有公开references/score命令；RTMW导出的兼容包可显式作为其他比较代码输入，但不会自动建立评分参考或执行评分。',
        '- 旧结果可能使 assess_impact 返回 legacy_unverified、scoring_eligible=None，并保留历史评分行为；这不等于证据已验证。人工 --positions-json 则标 reviewed_checkpoint，不是自动物理接触证明。',
        '- workflow.py --from-run 路径仅复制已完成产物并重新导出；不是新推理；GolfPose joint公开入口不提供该选项。','',
        '## 程序入口与主要产物','',
        '| 工作流 | 入口 | 默认结果根目录 |','| --- | --- | --- |',
        '| YOLO26n | python workflow.py video VIDEO | runs/workflows/videos/ |',
        '| GolfPose joint | python -m golfpose_workflow --video VIDEO | runs/golfpose_workflow/videos/ |',
        '| BlazePose heavy | python -m blazepose_workflow video VIDEO --model heavy | runs/blazepose_workflow/videos/ |',
        '| RTMW + SwingTrace | python -m rtmw_workflow video VIDEO；batch --input-dir DIR | rtmw_workflow/outputs/<batch>/<stem>/ |','',
        'YOLO/GolfPose：*_3d.npz/json、P1–P10 JPG、identified_frames.npz/json、workflow.json。RTMW另存wholebody.npz/json、swingtrace_detections.json、frame_evidence.json、downswing_criteria.json、rtmw_2d.mp4、stage_timing.json、run_status.json，以及批次根batch_summary.json/validation.json。BlazePose：*_pose.npz/json、骨架视频、选中图片及成功时的identified_frames.json。','',
        '## 源码定位与调用审计','',
        '下表列出详细节点及其所属演示阶段，表中序号仅用于源码清单。链接指向实现文件；L为本次AST读取的函数/类起始行。source_audit.json另存结束行、源码SHA256及该定义中的调用表达式；其中类的调用清单包含其方法，不能将其误认为所有调用都在一次运行中发生。','']
for d in GRAPHS:
    doc += [f'### {d.key}', '',f'![{d.title}]({d.key}.svg)','', '| 节点 | 所属演示阶段 | 操作 | 源码位置 |','| --- | --- | --- | --- |']
    for i,n in enumerate(d.nodes,1):
        s=n['resolved_source']
        src=f'[{s["file"]}](../../{s["file"]}) · `{s["symbol"]}` · L{s["line"]}' if s else '输入/概念性数据节点'
        doc.append(f'| {i:02d} `{n["id"]}` | {n["presentation_stage"]} | {n["title"]} | {src} |')
    doc += ['', '调用与数据依赖边：', '', '| 从节点 | 到节点 | 条件/数据 |', '| --- | --- | --- |']
    for e in d.edges:
        doc.append(f'| `{e["a"]}` | `{e["b"]}` | {e["label"] or "顺序调用/数据传递"}{"（可选/失败分支）" if e["dashed"] else ""} |')
    doc.append('')
doc += ['## 重建与检查','',
        '```powershell','python results/build_workflow_diagrams.py','```','',
        '生成器只读取源码，不导入模型、不读取挥杆视频、不执行推理。每个有源码关联的节点必须通过AST符号存在检查；阶段分组必须完整且不重复覆盖所有详细节点。逐图layout.json保存阶段、路由坐标与碰撞检查结果，连线不得穿过无关节点或注释框。SVG和PNG由同一几何坐标与字体度量生成；Mermaid采用TB方向与22px字体；HTML内嵌SVG提供离线缩放、平移与阶段追踪。布局实现位于 [workflow_diagram_layout.py](../workflow_diagram_layout.py)，内容归类位于 [workflow_diagram_content.py](../workflow_diagram_content.py)。','',
        '本次视觉更新由项目内Python生成器完成，无额外网络或第三方图表服务依赖。','']
(OUT/'README.md').write_text('\n'.join(doc),encoding='utf-8')
options=''.join(f'<option value="{i}">{html.escape(d.title)}</option>' for i,d in enumerate(GRAPHS))
panels=''.join(f'<section class="panel" id="panel{i}" style="display:{"block" if i==0 else "none"}">{raw}</section>' for i,raw in enumerate(svgs))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Golf workflow diagrams</title>
<style>*{box-sizing:border-box}body{margin:0;background:#e8edf3;color:#172b42;font:16px system-ui}header{padding:12px 20px;background:white;box-shadow:0 1px 8px #b8c5d1;display:flex;gap:10px;align-items:center;flex-wrap:wrap}select{max-width:520px;padding:8px;font:inherit}button,a{padding:7px;font:inherit}#canvas{overflow:auto;padding:18px;height:calc(100vh - 145px);cursor:grab;touch-action:auto}.panel{background:white;width:max-content;box-shadow:0 4px 24px #c3ccd5}svg{display:block;transform-origin:top left}p{margin:0 20px;padding:9px;font-size:15px}#value{min-width:160px}</style>
<header><strong>纵向工作流与分类注释</strong><select id="pick" aria-label="选择工作流">OPTIONS</select><button id="fit">适应宽度</button><button id="read">阅读模式</button><button id="full">100%</button><button id="reset">清除高亮</button><input id="zoom" aria-label="缩放" type="range" min="30" max="150" value="75"><span id="value">75%</span><a href="README.md">源码与说明</a></header><p>从上向下阅读。黑色箭头表示阶段顺序，蓝色虚线框归类工具、证据和元数据。拖拽空白平移；点选阶段或注释高亮关联；完整调用与分支见源码说明。</p><main id="canvas">PANELS</main>
<script>
let active=0;const pick=document.querySelector('#pick'),zoom=document.querySelector('#zoom'),canvas=document.querySelector('#canvas');
function current(){return document.querySelector('#panel'+active+' svg')}
function scale(v){zoom.value=v;let s=current();s.style.width=(Number(s.getAttribute('width'))*v/100)+'px';s.style.height=(Number(s.getAttribute('height'))*v/100)+'px';document.querySelector('#value').textContent=v+'% · 注释 '+(22*v/100).toFixed(1)+'px'}
function reset(){document.querySelectorAll('.muted,.selected').forEach(n=>n.classList.remove('muted','selected'))}
pick.onchange=()=>{document.querySelector('#panel'+active).style.display='none';active=Number(pick.value);document.querySelector('#panel'+active).style.display='block';canvas.scrollTop=0;canvas.scrollLeft=0;reset();scale(Number(zoom.value))};
zoom.oninput=()=>scale(Number(zoom.value));document.querySelector('#fit').onclick=()=>scale(Math.max(30,Math.min(150,Math.floor((canvas.clientWidth-40)/Number(current().getAttribute('width'))*100))));
document.querySelector('#read').onclick=()=>scale(75);document.querySelector('#full').onclick=()=>scale(100);document.querySelector('#reset').onclick=reset;
document.querySelectorAll('.card').forEach(card=>card.onclick=()=>{let selected=card.classList.contains('selected');reset();if(selected)return;card.classList.add('selected');let id=card.dataset.node;let keep=new Set([id]);current().querySelectorAll('.edge').forEach(e=>{let related=e.dataset.from===id||e.dataset.to===id;e.classList.toggle('muted',!related);if(related){keep.add(e.dataset.from);keep.add(e.dataset.to)}});current().querySelectorAll('.card').forEach(n=>n.classList.toggle('muted',!keep.has(n.dataset.node))) });
let pan=null;canvas.onpointerdown=e=>{if(e.target.closest('.card'))return;pan={x:e.clientX,y:e.clientY,left:canvas.scrollLeft,top:canvas.scrollTop};canvas.setPointerCapture(e.pointerId);canvas.style.cursor='grabbing'};canvas.onpointermove=e=>{if(!pan)return;canvas.scrollLeft=pan.left-e.clientX+pan.x;canvas.scrollTop=pan.top-e.clientY+pan.y};canvas.onpointerup=()=>{pan=null;canvas.style.cursor='grab'};canvas.onpointercancel=canvas.onpointerup;scale(75);
</script></html>'''.replace('OPTIONS',options).replace('PANELS',panels)
(OUT/'index.html').write_text(page,encoding='utf-8')
# Small contact sheet for visual QA; full PNGs retain original resolution.
sheet=Image.new('RGB',(1200,900),'#e8edf3');sd=ImageDraw.Draw(sheet)
for i,d in enumerate(GRAPHS):
    x=(i%3)*400;y=(i//3)*450
    thumb=Image.open(OUT/(d.key+'.png'));thumb.thumbnail((380,410))
    sheet.paste(thumb,(x,y+25));sd.text((x+5,y+5),d.key,fill='#172b42')
sheet.save(OUT/'overview.png')
print(json.dumps(dict(graphs=len(GRAPHS),nodes=sum(len(d.nodes) for d in GRAPHS),edges=sum(len(d.edges) for d in GRAPHS),output=str(OUT)),indent=2))

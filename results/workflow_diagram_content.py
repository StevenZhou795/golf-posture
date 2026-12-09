"""Source-backed stage groups and classified annotations for workflow figures."""


def stage(title, shape, side, category, notes, members):
    return dict(title=title, shape=shape, side=side, category=category,
                notes=notes, members=members.split())


def stages_for(key):
    if key in ('01_yolo26n', '02_golfpose_joint', '04_rtmw'):
        rtmw = key == '04_rtmw'
        joint = key == '02_golfpose_joint'
        inference_members = ('entry load decode lock rtmw adapter club map associate proxy' if rtmw else
                             'entry roi det joint recover fusion club' if joint else
                             'entry roi det identity body club map retry')
        models = (['RTMW-X: 133 body landmarks stored', 'YOLOX target lock; SwingTrace club boxes',
                   '17 body points + 2 box-centre proxies'] if rtmw else
                  ['YOLOX golfer-with-club detection', 'GolferViTPose: joint 17 body + 5 club',
                   'Conditional body fusion; club crop retry'] if joint else
                  ['YOLOX person / club detection', 'YOLO26n body + ClubViTPose club points',
                   'Body identity lock; shaft crop retry'])
        return [
            stage('Source video\nand configuration', 'cylinder', 'right', 'Dataset & input metadata',
                  ['Original frames, FPS and source indices', 'Model weights and workflow-local paths',
                   'Optional golfer ROI / reviewed positions'], 'roi' if rtmw else 'source'),
            stage('Automated\n2D inference', 'process', 'left', 'Code, models & tools', models, inference_members),
            stage('Preliminary\n2D trajectories', 'output', 'right', 'Intermediate results & metadata',
                  ['Swing2D: points, validity and filled tracks', 'Confidence, boxes and detection provenance',
                   'RTMW also saves native 133-point tracks' if rtmw else '22 points adapted to 19 for 3D lifting'],
                  'join native' if rtmw else 'join'),
            stage('Evidence and\nquality checks', 'diamond', 'left', 'Evidence, review & failure conditions',
                  ['P1 / P4 anchors; ball-image evidence for P7', 'Optional reviewed positions / manual ball spot',
                   'Coverage or skeleton failure → diagnostics',
                   'RTMW passes no shaft-angle measurements' if rtmw else 'Optional shaft-angle measurements aid tracking'],
                  'adapt prepare angles track anchors ball contact quality fail'),
            stage('3D reconstruction\nand refinement', 'process', 'right', 'Processing methods',
                  ['Normalize to a 1280 × 720 virtual canvas', 'MixSTE2: 243-frame windows, mirror averaging',
                   'Constrained club geometry refinement'], 'canvas lift refine'),
            stage('P1–P10 selection', 'process', 'left', 'Selection rules & saved sequence',
                  ['Ordered joint selection with rule fallback', 'Source stills, 3D panels and P7 bracket',
                   'Full-sequence NPZ / JSON retain provenance'], 'select render arrays'),
            stage('Validate export\nand P7 evidence', 'diamond', 'right', 'Validation & analysis',
                  ['Ten distinct, increasing source indices', 'Finite selected poses and required images',
                   'P7 evidence controls scoring eligibility'], 'export'),
            stage('Final output bundle', 'output', 'right', 'Files, metadata & downstream use',
                  (['Selected-frame NPZ / JSON; P1–P10 JPG', 'Frame evidence, timing and batch status',
                    'Validation audits files; scoring is external'] if rtmw else
                   ['identified_frames.npz / JSON; P1–P10 JPG', 'workflow.json and latest-video manifest',
                    'Separate optional reference / score command']),
                  'selected enrich evidence batch score_note' if rtmw else 'selected publish score_note'),
        ]
    if key == '03_blazepose':
        return [
            stage('Source video', 'cylinder', 'right', 'Dataset & input metadata',
                  ['Decoded frames, source index and image size', 'Monotonic timestamps; nominal FPS retained',
                   'Optional golfer box; heavy model by default'], 'source'),
            stage('Automated\nbody inference', 'process', 'left', 'Code, models & tools',
                  ['MediaPipe PoseLandmarker VIDEO mode', 'Candidate selection and golfer continuity',
                   'Full-frame pass + optional enlarged ROI pass', 'Native GHUM world coordinates; no 3D lifter'],
                  'entry pass1 choose roi pass2 merge miss skip'),
            stage('Preliminary\nbody trajectories', 'output', 'right', 'Intermediate results & metadata',
                  ['33 native landmarks → subset of 23', 'Image / world tracks, visibility and presence',
                   'Found flags, candidate counts and crop source'], 'raw'),
            stage('Trajectory cleaning', 'process', 'left', 'Processing methods',
                  ['Presence gate; short-gap filling; smoothing', '3D bone normalization; hip-centred metres',
                   'Preserve observed and filled data separately'], '2d 3d'),
            stage('Swing coverage\nand P1–P10 selection', 'diamond', 'right', 'Selection rules & evidence limits',
                  ['Hands, arm elevation and ordered events', 'P7 is a lowest-hands proxy after the top',
                   'P2 / P6 / P8 use arm-based proxies', 'Coverage failure keeps an error summary'],
                  'signals p7 arm finish fail'),
            stage('Saved trajectories\nand visualizations', 'output', 'left', 'Results & provenance',
                  ['*_pose.npz: raw image/world + cleaned arrays', '*_pose.json: selection, missingness or error',
                   'Skeleton video and available selected stills'], 'save render summary'),
            stage('Selection\navailable?', 'diamond', 'right', 'Export condition',
                  ['Success → position indices and times_ms', 'Failure → retain artifacts, then raise error',
                   'No ball-contact eligibility gate'], 'export'),
            stage('Final body-only outputs', 'output', 'right', 'Files & downstream scope',
                  ['identified_frames.json on successful selection', 'Workflow-local run directory and selected JPGs',
                   'No selected-frame NPZ or public score command'], 'done'),
        ]
    if key == '05_shared_core':
        return [
            stage('Swing2D input', 'cylinder', 'right', 'Data & input metadata',
                  ['Points, valid / filled masks, boxes and scores', 'YOLO26n / GolfPose / RTMW backend outputs',
                   'Optional reviewed positions and ball spot'], 'input'),
            stage('Trajectory preparation', 'process', 'left', 'Code & processing methods',
                  ['Adapt point count; trim absent outro', 'Fill short gaps; smooth; infer view / handedness',
                   'Track club with confidence and wrist anchors'], 'adapt raw filled view club'),
            stage('Preliminary anchors\nand contact evidence', 'output', 'right', 'Intermediate results & metadata',
                  ['P1 / P4 anchors and bounded P7 search', 'Independent ball presence and club proximity',
                   'Save contact bracket before 3D lifting'], 'anchors ball contact bracket'),
            stage('Evidence and\nquality checks', 'diamond', 'left', 'Review & failure conditions',
                  ['Reviewed positions override automatic anchors', 'Check early-swing coverage and skeleton loss',
                   'Failure preserves available diagnostics'], 'review coverage bad'),
            stage('3D reconstruction\nand refinement', 'process', 'right', 'Models & processing methods',
                  ['Virtual-canvas normalization', 'MixSTE2 temporal lifting with mirror averaging',
                   'Club geometry refinement; retain before/after'], 'normalize lift refine'),
            stage('P1–P10 results', 'output', 'left', 'Selection & result metadata',
                  ['Initial rule candidates + joint dynamic program', 'Retain rule results when joint selection fails',
                   'Persist full sequences, stills and 3D panels'], 'rules dp fallback save'),
            stage('Export and\nimpact assessment', 'diamond', 'right', 'Validation & analysis',
                  ['Ten ordered indices, finite 3D and images', 'P7 eligibility from contact / review metadata',
                   'Legacy eligibility may remain unverified'], 'export eligibility'),
            stage('Final selected bundle', 'output', 'right', 'Files & optional comparison',
                  ['identified_frames.npz / JSON + provenance', 'Explicit downstream posture comparison only',
                   'Ineligible P7 → partial score; pose_score=None'], 'bundle score'),
        ]
    if key == '06_references_scoring':
        return [
            stage('Reference sheets\nand saved video bundle', 'cylinder', 'right', 'Datasets & metadata',
                  ['One reference JPG sheet for each P1–P10', 'Saved identified_frames.npz + matching JSON',
                   'Reference / score are separate commands'], 'entry sheets bundle'),
            stage('Automated\nreference construction', 'process', 'left', 'Code, models & tools',
                  ['Crop panels and infer view-specific poses', 'MixSTE2 still lifting; align whole-body views',
                   'Club overlay is a visualization branch'], 'panels still align overlay'),
            stage('Preliminary\nreference poses', 'output', 'right', 'Intermediate results & metadata',
                  ['joints.npz stores numerical reference_3d', 'Reference and overlay JPGs show visualizations',
                   'Reference poses are not independent GT'], 'reference'),
            stage('Reference and\nvideo validation', 'diamond', 'left', 'Validation & evidence checks',
                  ['Validate ten finite references and images', 'Validate saved video poses and matching indices',
                   'Assess P7 eligibility; skip if ineligible'], 'validate_ref validate_video impact'),
            stage('Matched\nP1–P10 pose pairs', 'output', 'right', 'Prepared comparison data',
                  ['Pair each video stage with its reference stage', 'Normalize poses and lead-side handling',
                   'Yaw alignment for comparison visualization'], 'match normalize'),
            stage('Posture evaluation\nand analysis', 'diamond', 'left', 'Methods & interpretation',
                  ['14 angle features and available-feature means', 'Report complete or partial posture similarity',
                   'No calibrated accuracy or pass/fail threshold'], 'angles partial'),
            stage('Final score outputs', 'output', 'right', 'Files, metadata & provenance',
                  ['score.json and per-position comparison JPGs', 'Feature scores, coverage and impact state',
                   'workflow.json and latest-score manifest'], 'save'),
        ]
    raise ValueError(f'No presentation content for {key}')

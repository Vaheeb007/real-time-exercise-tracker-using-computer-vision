import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from datetime import datetime

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

CYAN   = (255, 210,   0)
GREEN  = ( 60, 255, 120)
GOLD   = (  0, 195, 255)
RED    = ( 30,  30, 220)
PURPLE = (240,  60, 200)
ORANGE = (  0, 140, 255)
WHITE  = (255, 255, 255)
DIM    = (150, 110,   0)
DARK   = ( 14,  14,  14)
BLACK  = (  0,   0,   0)

EXERCISES = {
    '1': {'name': 'PUSH-UPS',       'color': CYAN,   'up': 160, 'down':  75, 'cal': 0.32},
    '2': {'name': 'SQUATS',          'color': GREEN,  'up': 168, 'down':  98, 'cal': 0.35},
    '3': {'name': 'JUMPING JACKS',  'color': PURPLE, 'up': 145, 'down':  28, 'cal': 0.20},
    '4': {'name': 'LUNGES',          'color': ORANGE, 'up': 168, 'down':  92, 'cal': 0.30},
    '5': {'name': 'BICEP CURLS',    'color': GOLD,   'up': 158, 'down':  48, 'cal': 0.15},
    '6': {'name': 'SHOULDER PRESS', 'color': RED,    'up': 168, 'down':  82, 'cal': 0.22},
}

def new_state():
    return {'count': 0, 'stage': None, 'flash': 0, 'good': 0}

def angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc  = a - b, c - b
    cos     = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

def pt(lm, name, w, h):
    p = lm[mp_pose.PoseLandmark[name].value]
    return [p.x * w, p.y * h]

def vis(lm, name):
    return lm[mp_pose.PoseLandmark[name].value].visibility

def get_angles(eid, lm, w, h):
    try:
        if eid == '1':
            la = angle(pt(lm,'LEFT_SHOULDER',w,h),  pt(lm,'LEFT_ELBOW',w,h),  pt(lm,'LEFT_WRIST',w,h))
            ra = angle(pt(lm,'RIGHT_SHOULDER',w,h), pt(lm,'RIGHT_ELBOW',w,h), pt(lm,'RIGHT_WRIST',w,h))
            w2 = 'Keep arms even — uneven elbows detected' if abs(la-ra) > 25 else None
            return la, ra, w2
        if eid == '2':
            if vis(lm,'LEFT_KNEE') < 0.5 and vis(lm,'RIGHT_KNEE') < 0.5:
                return 0, 0, 'Step back — full legs must be visible'
            la = angle(pt(lm,'LEFT_HIP',w,h),  pt(lm,'LEFT_KNEE',w,h),  pt(lm,'LEFT_ANKLE',w,h))
            ra = angle(pt(lm,'RIGHT_HIP',w,h), pt(lm,'RIGHT_KNEE',w,h), pt(lm,'RIGHT_ANKLE',w,h))
            w2 = 'Uneven knees — keep balance' if abs(la-ra) > 20 else None
            return la, ra, w2
        if eid == '3':
            la = angle(pt(lm,'LEFT_HIP',w,h),  pt(lm,'LEFT_SHOULDER',w,h),  pt(lm,'LEFT_WRIST',w,h))
            ra = angle(pt(lm,'RIGHT_HIP',w,h), pt(lm,'RIGHT_SHOULDER',w,h), pt(lm,'RIGHT_WRIST',w,h))
            w2 = 'Raise both arms equally' if abs(la-ra) > 28 else None
            return la, ra, w2
        if eid == '4':
            la = angle(pt(lm,'LEFT_HIP',w,h),  pt(lm,'LEFT_KNEE',w,h),  pt(lm,'LEFT_ANKLE',w,h))
            ra = angle(pt(lm,'RIGHT_HIP',w,h), pt(lm,'RIGHT_KNEE',w,h), pt(lm,'RIGHT_ANKLE',w,h))
            w2 = 'Keep front knee above ankle' if min(la,ra) < 80 else None
            return la, ra, w2
        if eid == '5':
            la = angle(pt(lm,'LEFT_SHOULDER',w,h),  pt(lm,'LEFT_ELBOW',w,h),  pt(lm,'LEFT_WRIST',w,h))
            ra = angle(pt(lm,'RIGHT_SHOULDER',w,h), pt(lm,'RIGHT_ELBOW',w,h), pt(lm,'RIGHT_WRIST',w,h))
            w2 = 'Lock elbows to sides' if abs(la-ra) > 22 else None
            return la, ra, w2
        if eid == '6':
            la = angle(pt(lm,'LEFT_SHOULDER',w,h),  pt(lm,'LEFT_ELBOW',w,h),  pt(lm,'LEFT_WRIST',w,h))
            ra = angle(pt(lm,'RIGHT_SHOULDER',w,h), pt(lm,'RIGHT_ELBOW',w,h), pt(lm,'RIGHT_WRIST',w,h))
            w2 = 'Push both arms evenly' if abs(la-ra) > 20 else None
            return la, ra, w2
    except:
        pass
    return 0, 0, None

def count_rep(state, avg, ex):
    if avg > ex['up'] - 8:
        state['stage'] = 'UP'
    if avg < ex['down'] + 8 and state['stage'] == 'UP':
        state['stage'] = 'DOWN'
        state['count'] += 1
        state['flash']  = 16
        state['good']  += 1
    return state

def tip_text(eid, avg, ex):
    mid = (ex['up'] + ex['down']) / 2
    tips = {
        '1': ('Lower your chest to the floor', 'Push back up — core tight',       'Keep body straight'),
        '2': ('Go deeper — thighs parallel',   'Drive through heels to stand',    'Knees over toes'),
        '3': ('Jump — raise arms above head',  'Bring arms and legs together',    'Keep steady rhythm'),
        '4': ('Step and lower your knee',      'Push back to starting position',  'Torso upright'),
        '5': ('Curl up — squeeze biceps',      'Lower slowly — feel the stretch', 'Elbows fixed at sides'),
        '6': ('Press arms fully overhead',     'Lower to shoulder height slowly', 'Brace your core'),
    }
    t = tips.get(eid, ('Keep going', 'Keep going', 'Keep going'))
    if avg > mid:   return t[0]
    if avg <= mid:  return t[1]
    return t[2]

def panel(img, x1, y1, x2, y2, color=DIM, alpha=0.82):
    roi = img[y1:y2, x1:x2]
    if roi.size == 0: return
    ov = np.full_like(roi, DARK)
    cv2.addWeighted(ov, 1-alpha, roi, alpha, 0, roi)
    img[y1:y2, x1:x2] = roi
    cv2.rectangle(img, (x1,y1), (x2,y2), color, 1)

def vbar(img, x, y1, y2, prog, color, bw=28):
    h = y2 - y1
    f = int(h * np.clip(prog, 0, 1))
    cv2.rectangle(img, (x,y1),   (x+bw,y2), (22,22,22), -1)
    if f > 0:
        cv2.rectangle(img, (x,y2-f), (x+bw,y2), color, -1)
    cv2.rectangle(img, (x,y1),   (x+bw,y2), color, 2)

def text(img, t, x, y, color=WHITE, scale=0.65, thick=1):
    cv2.putText(img, t, (x,y), cv2.FONT_HERSHEY_DUPLEX, scale, BLACK, thick+2)
    cv2.putText(img, t, (x,y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick)

def arc(img, cx, cy, r, ang, color):
    cv2.ellipse(img, (int(cx),int(cy)), (r,r), 0, -90, int(-90+ang), color, 2)
    cv2.circle(img,  (int(cx),int(cy)), 5, color, -1)

def startup(frame, w, h):
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (w,h), (0,0,0), -1)
    cv2.addWeighted(ov, 0.5, frame, 0.5, 0, frame)
    panel(frame, w//2-340, h//2-195, w//2+340, h//2+195, CYAN, 0.90)
    cv2.rectangle(frame, (w//2-340,h//2-195), (w//2+340,h//2+195), CYAN, 2)
    text(frame, 'AI FITNESS TRACKER',          w//2-255, h//2-138, CYAN,  1.45, 3)
    text(frame, 'COMPUTER VISION  |  FULL BODY DETECTION', w//2-290, h//2-90, DIM, 0.68, 1)
    cv2.line(frame, (w//2-316,h//2-64), (w//2+316,h//2-64), DIM, 1)
    cols = [(w//2-310, w//2-10), (w//2+10, w//2+310)]
    items = [
        ('[1] PUSH-UPS',       CYAN),
        ('[2] SQUATS',         GREEN),
        ('[3] JUMPING JACKS',  PURPLE),
        ('[4] LUNGES',         ORANGE),
        ('[5] BICEP CURLS',    GOLD),
        ('[6] SHOULDER PRESS', RED),
    ]
    for i,(t2,c) in enumerate(items):
        cx = cols[i%2][0]
        cy = h//2 - 36 + (i//2)*38
        text(frame, t2, cx, cy, c, 0.70, 1)
    cv2.line(frame, (w//2-316,h//2+74), (w//2+316,h//2+74), DIM, 1)
    text(frame, 'Python  |  OpenCV  |  MediaPipe  |  NumPy', w//2-268, h//2+102, WHITE, 0.60, 1)
    cv2.line(frame, (w//2-316,h//2+148), (w//2+316,h//2+148), DIM, 1)
    if int(time.time()*2) % 2 == 0:
        text(frame, 'PRESS  SPACE  TO  BEGIN', w//2-210, h//2+185, GREEN, 0.98, 2)
    return frame

def guide(frame, eid, w, h):
    ex  = EXERCISES[eid]
    col = ex['color']
    ov  = frame.copy()
    cv2.rectangle(ov,(0,0),(w,h),(0,0,0),-1)
    cv2.addWeighted(ov,0.5,frame,0.5,0,frame)
    panel(frame, w//2-370, h//2-130, w//2+370, h//2+130, col, 0.88)
    cv2.rectangle(frame,(w//2-370,h//2-130),(w//2+370,h//2+130),col,2)
    text(frame, f"SELECTED: {ex['name']}", w//2-250, h//2-82, col, 1.15, 2)
    cv2.line(frame,(w//2-350,h//2-52),(w//2+350,h//2-52),DIM,1)
    GUIDE = {
        '1': ('Get into push-up plank position on the floor', 'Camera must see your FULL SIDE PROFILE'),
        '2': ('Stand FACING camera — step back 2 metres',     'Full body head to ankle must be visible'),
        '3': ('Stand FACING camera — arms need room to open', 'Full body must fit in the frame'),
        '4': ('Stand FACING camera — step back 2 metres',     'Full legs including ankles must be visible'),
        '5': ('Stand FACING camera — elbows visible at sides','Arms must be fully visible from shoulder'),
        '6': ('Stand FACING camera — full upper body in frame','Arms must extend fully overhead'),
    }
    g1, g2 = GUIDE.get(eid, ('Stand in front of camera','Full body visible'))
    text(frame, g1, w//2-330, h//2+4,  WHITE, 0.66, 1)
    text(frame, g2, w//2-330, h//2+36, DIM,   0.62, 1)
    cv2.line(frame,(w//2-350,h//2+58),(w//2+350,h//2+58),DIM,1)
    if int(time.time()*2) % 2 == 0:
        text(frame, 'PRESS  SPACE  WHEN  READY', w//2-240, h//2+100, GREEN, 0.96, 2)
    text(frame, 'Keys 1-6 to switch exercise', w//2-168, h//2+122, DIM, 0.52, 1)
    return frame

def draw_ui(frame, eid, state, la, ra, all_states, fps, elapsed, paused, w, h):
    ex    = EXERCISES[eid]
    color = ex['color']
    TOP, BOT = 115, h - 95

    panel(frame, 0, 0, w, 110, color, 0.86)
    cv2.line(frame, (0,110), (w,110), color, 1)
    text(frame, ex['name'], 18, 64, color, 1.85, 3)
    text(frame, 'AI FITNESS TRACKER  |  COMPUTER VISION', 18, 90, DIM, 0.50, 1)

    rep_col = GREEN if state['flash'] > 0 else WHITE
    if state['flash'] > 0: state['flash'] -= 1
    text(frame, 'REPS', w//2-36, 28, DIM, 0.60, 1)
    text(frame, str(state['count']), w//2-44, 104, rep_col, 3.40, 6)

    st    = state.get('stage') or '---'
    stcol = GREEN if st == 'UP' else GOLD if st == 'DOWN' else (80,80,80)
    panel(frame, w-208, 14, w-10, 60, stcol, 0.85)
    text(frame, st, w-196, 50, stcol, 1.25, 2)

    fps_col = GREEN if fps > 20 else GOLD if fps > 12 else RED
    text(frame, f'FPS {fps}', w-196, 88, fps_col, 0.56, 1)

    up_a, dn_a = ex['up'], ex['down']
    lp = float(np.clip((la - dn_a) / (up_a - dn_a + 1e-9), 0, 1))
    rp = float(np.clip((ra - dn_a) / (up_a - dn_a + 1e-9), 0, 1))
    vbar(frame, 10,   TOP, BOT, lp, color)
    vbar(frame, w-42, TOP, BOT, rp, color)
    text(frame, 'L', 12,   TOP-20, color, 0.95, 2)
    text(frame, 'R', w-42, TOP-20, color, 0.95, 2)
    text(frame, f'{int(la)}', 4,     BOT+28, WHITE, 0.72, 2)
    text(frame, f'{int(ra)}', w-50,  BOT+28, WHITE, 0.72, 2)

    sym   = abs(la - ra)
    score = int(np.clip(100 - sym * 2, 0, 100))
    acc   = int(state['good'] / max(state['count'], 1) * 100)
    sc_c  = GREEN if score >= 80 else GOLD if score >= 55 else RED
    ac_c  = GREEN if acc   >= 80 else GOLD if acc   >= 55 else RED

    PX, PY = 52, TOP
    panel(frame, PX, PY, w-52, PY+112, color, 0.84)
    text(frame, 'FORM SCORE', PX+12, PY+24, DIM, 0.66, 1)
    text(frame, f"{score}%  {'EXCELLENT' if score>=80 else 'GOOD' if score>=55 else 'POOR'}",
         PX+12, PY+56, sc_c, 1.08, 2)
    cv2.line(frame, (PX+10,PY+64), (w-54,PY+64), DIM, 1)
    text(frame, 'ACCURACY', PX+12, PY+82, DIM, 0.64, 1)
    text(frame, f"{acc}%  {'EXCELLENT' if acc>=80 else 'GOOD' if acc>=55 else 'POOR'}",
         PX+12, PY+106, ac_c, 0.80, 2)

    m, s = divmod(int(elapsed), 60)
    tc = GREEN if elapsed < 120 else GOLD if elapsed < 300 else RED
    text(frame, 'TIME',           w//2-32, PY+26, DIM, 0.66, 1)
    text(frame, f'{m:02d}:{s:02d}', w//2-52, PY+76, tc,  1.08, 2)

    total_cal = sum(all_states[k]['count'] * EXERCISES[k]['cal'] for k in EXERCISES)
    text(frame, 'CAL',          w//2+22, PY+26, DIM,    0.56, 1)
    text(frame, f'{total_cal:.1f}', w//2+18, PY+76, ORANGE, 1.08, 2)

    SX, SY = w-190, TOP+120
    SH = 42 + len(EXERCISES)*50
    panel(frame, SX, SY, w-6, SY+SH, DIM, 0.85)
    text(frame, 'SCOREBOARD', SX+10, SY+24, DIM, 0.57, 1)
    cv2.line(frame, (SX+6,SY+30), (w-8,SY+30), DIM, 1)
    for i,(k,ex2) in enumerate(EXERCISES.items()):
        yy  = SY + 30 + (i+1)*48
        act = k == eid
        c2  = ex2['color'] if act else (48,44,26)
        st2 = all_states[k]
        ea  = int(st2['good']/st2['count']*100) if st2['count'] > 0 else 100
        text(frame, f"{k}:{ex2['name'][:4]}  {st2['count']:>3}  {ea}%", SX+12, yy, c2, 0.68, 2 if act else 1)
        if act:
            cv2.rectangle(frame, (SX+3,yy-22),(SX+7,yy+4), color, -1)

    warn = None
    avg  = (la + ra) / 2
    if la > 0 and ra > 0 and abs(la - ra) > 22:
        warn = f'Uneven movement  L:{int(la)}  R:{int(ra)}  — correct your form'

    if warn:
        panel(frame, 0, h-138, w, h-88, RED, 0.88)
        cv2.rectangle(frame,(0,h-138),(w,h-88),RED,2)
        text(frame, warn, 16, h-106, (140,140,255), 0.78, 2)

    panel(frame, 0, h-82, w, h, color, 0.86)
    cv2.line(frame, (0,h-82), (w,h-82), color, 1)
    tip = tip_text(eid, avg, ex) if la > 0 else 'Step back — ensure full body is visible in frame'
    text(frame, f'  {tip}', 14, h-44, GOLD, 0.88, 2)
    text(frame, 'Keys: 1-6=Switch Exercise   SPACE=Pause   R=Reset   S=Snapshot   Q=Quit',
         14, h-16, DIM, 0.43, 1)

    if paused:
        ov = frame.copy()
        cv2.rectangle(ov,(0,0),(w,h),(0,0,0),-1)
        cv2.addWeighted(ov,0.40,frame,0.60,0,frame)
        text(frame, 'PAUSED  —  PRESS SPACE TO RESUME', w//2-298, h//2+10, GOLD, 1.10, 3)

    cv2.rectangle(frame, (1,1), (w-2,h-2), color, 2)
    return frame

def save_csv(all_states, elapsed):
    m, s   = divmod(int(elapsed), 60)
    fname  = f"workout_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    total_cal = sum(all_states[k]['count'] * EXERCISES[k]['cal'] for k in EXERCISES)
    with open(fname,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['Date','Exercise','Reps','Accuracy(%)','Calories','Duration'])
        for k,st in all_states.items():
            a   = int(st['good']/st['count']*100) if st['count'] > 0 else 0
            cal = round(st['count']*EXERCISES[k]['cal'],2)
            w.writerow([datetime.now().strftime('%Y-%m-%d %H:%M'),
                        EXERCISES[k]['name'], st['count'], a, cal, f'{m:02d}:{s:02d}'])
        w.writerow([])
        w.writerow(['TOTAL REPS',    sum(s['count'] for s in all_states.values())])
        w.writerow(['TOTAL CALORIES',f'{total_cal:.1f} kcal'])
        w.writerow(['DURATION',      f'{m:02d}:{s:02d}'])
    print(f'\n  CSV saved  ->  {fname}')

def print_summary(all_states, elapsed):
    m, s = divmod(int(elapsed),60)
    total = sum(st['count'] for st in all_states.values())
    total_cal = sum(all_states[k]['count']*EXERCISES[k]['cal'] for k in EXERCISES)
    print('\n' + '='*50)
    print('           WORKOUT SUMMARY')
    print('='*50)
    print(f"  Session Time    {m:02d}:{s:02d}")
    print(f"  Total Calories  {total_cal:.1f} kcal")
    print('-'*50)
    for k,st in all_states.items():
        a   = int(st['good']/st['count']*100) if st['count'] > 0 else 0
        cal = st['count']*EXERCISES[k]['cal']
        print(f"  {EXERCISES[k]['name']:<18} {st['count']:>3} reps  {a}% acc  {cal:.1f} kcal")
    print('-'*50)
    print(f"  {'TOTAL REPS':<18} {total:>3}")
    print('='*50)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not found. Connect webcam and try again.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    all_states = {k: new_state() for k in EXERCISES}
    eid        = '2'
    screen     = 'tracker'
    paused     = False
    start_time = time.time()
    pause_acc  = 0.0
    pause_t    = 0.0
    prev_time  = time.time()

    DOT  = mp_drawing.DrawingSpec(thickness=6, circle_radius=7)
    LINE = mp_drawing.DrawingSpec(color=WHITE, thickness=2, circle_radius=3)

    with mp_pose.Pose(
        static_image_mode        = False,
        model_complexity         = 2,
        smooth_landmarks         = True,
        enable_segmentation      = False,
        min_detection_confidence = 0.45,
        min_tracking_confidence  = 0.45,
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame    = cv2.flip(frame, 1)
            h, w, _  = frame.shape
            key      = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            if key in [ord(str(i)) for i in range(1,7)]:
                eid    = chr(key)
                screen = 'guide'
                continue

            if screen == 'startup':
                frame = startup(frame, w, h)
                cv2.imshow('AI Fitness Tracker', frame)
                if key == ord(' '):
                    screen = 'guide'
                continue

            if screen == 'guide':
                frame = guide(frame, eid, w, h)
                cv2.imshow('AI Fitness Tracker', frame)
                if key == ord(' '):
                    screen     = 'tracker'
                    start_time = time.time()
                    pause_acc  = 0.0
                continue

            if key == ord(' '):
                if not paused:
                    pause_t = time.time()
                    paused  = True
                else:
                    pause_acc += time.time() - pause_t
                    paused     = False

            if key == ord('r'):
                all_states[eid] = new_state()

            if key == ord('s'):
                fname = f"snap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(fname, frame)
                print(f'  Snapshot saved -> {fname}')

            now     = time.time()
            fps     = int(1.0 / (now - prev_time + 1e-9))
            prev_time = now
            elapsed = (now - start_time - pause_acc) if not paused else (pause_t - start_time - pause_acc)

            la = ra = 0.0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = pose.process(rgb)
            rgb.flags.writeable = True
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            if res.pose_landmarks:
                lm    = res.pose_landmarks.landmark
                color = EXERCISES[eid]['color']

                DOT2 = mp_drawing.DrawingSpec(color=color, thickness=6, circle_radius=7)
                mp_drawing.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS, DOT2, LINE)

                la, ra, _ = get_angles(eid, lm, w, h)

                if not paused and la > 0 and ra > 0:
                    avg = (la + ra) / 2
                    all_states[eid] = count_rep(all_states[eid], avg, EXERCISES[eid])

                try:
                    if eid in ('1','5','6'):
                        le = lm[mp_pose.PoseLandmark.LEFT_ELBOW.value]
                        re = lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
                        arc(frame, le.x*w, le.y*h, 34, la, color)
                        arc(frame, re.x*w, re.y*h, 34, ra, color)
                        text(frame, f'{int(la)}', int(le.x*w)+38, int(le.y*h)+6, color, 0.70, 2)
                        text(frame, f'{int(ra)}', int(re.x*w)-78, int(re.y*h)+6, color, 0.70, 2)
                    elif eid in ('2','4'):
                        lk = lm[mp_pose.PoseLandmark.LEFT_KNEE.value]
                        rk = lm[mp_pose.PoseLandmark.RIGHT_KNEE.value]
                        arc(frame, lk.x*w, lk.y*h, 34, la, color)
                        arc(frame, rk.x*w, rk.y*h, 34, ra, color)
                        text(frame, f'{int(la)}', int(lk.x*w)+38, int(lk.y*h)+6, color, 0.70, 2)
                        text(frame, f'{int(ra)}', int(rk.x*w)-78, int(rk.y*h)+6, color, 0.70, 2)
                    elif eid == '3':
                        ls = lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                        rs = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
                        arc(frame, ls.x*w, ls.y*h, 34, la, color)
                        arc(frame, rs.x*w, rs.y*h, 34, ra, color)
                        text(frame, f'{int(la)}', int(ls.x*w)+38, int(ls.y*h)+6, color, 0.70, 2)
                        text(frame, f'{int(ra)}', int(rs.x*w)-78, int(rs.y*h)+6, color, 0.70, 2)
                except:
                    pass

            frame = draw_ui(frame, eid, all_states[eid], la, ra,
                            all_states, fps, elapsed, paused, w, h)
            cv2.imshow('AI Fitness Tracker', frame)

    cap.release()
    cv2.destroyAllWindows()
    elapsed = time.time() - start_time - pause_acc
    print_summary(all_states, elapsed)
    if sum(s['count'] for s in all_states.values()) > 0:
        save_csv(all_states, elapsed)

if __name__ == '__main__':
    main()

"""Etalon v2.2: bounded, format-neutral comparison of separated views.

A conservative path for three orthographic views and one spatial view. It uses
independent translation, never rescales a single view to make it match. Raster
text comparison is visual evidence, not OCR or verification of physical units.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import re
import cv2
import fitz
import numpy as np
from app.ai.common.views import find_views, similarity, canonical
from app.ai.common.sheet_evidence import sheet_evidence
from app.ai.common.dimension_annotations import compare_dimension_annotations
from app.ai.etalon.reporting import _backend_json_safe, _save_rgb_image, overall_grade_label
from app.ai.drawing_ai_v2.rubrics import ETALON_RUBRIC
from app.ai.etalon.visible_section import detect_hatch_region, score_visible_section_15
from app.ai.optional.roles import analyze_projection_roles


MODULES = ('frame_titleblock_3','placement_6','line_types_8','dimension_12','projections_18','projection_sections_10','visible_view_24','visible_section_15','cleanliness_4')


def _prepare(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    scale=min(1800/max(h,w),1.5)
    gray=cv2.resize(gray,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA if scale<=1 else cv2.INTER_LINEAR)
    # Bright backgrounds: preserve thin and antialiased strokes, avoid treating
    # fractional interpolation pixels as solid ink. Other inputs use legacy path.
    if np.median(gray)<225 or min(h,w)<300:
        return None
    ink=np.uint8(gray<205)*255
    sheet=sheet_evidence(ink)
    views,clean=find_views(ink,exclude=sheet['title_box'])
    return dict(gray=gray,ink=ink,sheet=sheet,views=views,clean=clean)


def _crop(mask,box,pad=12):
    x,y,X,Y=box; h,w=mask.shape
    return mask[max(0,y-pad):min(h,Y+pad),max(0,x-pad):min(w,X+pad)]


def _pair(ref,stu,ri,si):
    rb,sb=ri['box'],si['box']; x,y,X,Y=rb; a,b,A,B=sb
    # Comparing normalized sheet pixels preserves the relative size of views.
    size=min((X-x)/(A-a),(A-a)/(X-x),(Y-y)/(B-b),(B-b)/(Y-y))
    if size<.65: return None
    shape=similarity(canonical(_crop(ref,rb,0)),canonical(_crop(stu,sb,0)),2)
    if shape<.48: return None
    r=_crop(ref,rb); s=_crop(stu,sb)
    # Use template correlation on small, centered canvases to absorb raster edge
    # shifts (a few pixels only); arbitrary translation already removed by ROI.
    H=max(r.shape[0],s.shape[0])+20; W=max(r.shape[1],s.shape[1])+20
    def centered(m):
        out=np.zeros((H,W),np.uint8); yy=(H-m.shape[0])//2;xx=(W-m.shape[1])//2
        out[yy:yy+m.shape[0],xx:xx+m.shape[1]]=m
        return out
    r,s=centered(r),centered(s)
    cc=cv2.matchTemplate(s,r[4:-4,4:-4],cv2.TM_CCORR_NORMED)
    _,_,_,(px,py)=cv2.minMaxLoc(cc)
    dx,dy=4-px,4-py
    aligned=cv2.warpAffine(s,np.float32([[1,0,dx],[0,1,dy]]),(W,H),flags=cv2.INTER_NEAREST)
    q=similarity(r,aligned,2)
    strict=similarity(r,aligned,1)
    # Relative size is not erased by canonical matching.
    q*=min(1.,size/.97)
    if q<.42: return None
    return dict(reference_box=rb,student_box=sb,spatial=bool(ri['spatial_candidate']),student_spatial=bool(si['spatial_candidate']),similarity=q,strict_similarity=strict,size_ratio=size,shift=[round((x+X-a-A)/2)+dx,round((y+Y-b-B)/2)+dy],r=r,s=aligned)


def _assign(r,s):
    rr,ss=r['views'],s['views']
    pairs={}
    for i,ri in enumerate(rr):
        for j,si in enumerate(ss):
            # A strongly identified spatial view may not be used as a 2D match.
            if ri['spatial_candidate'] != si['spatial_candidate']: continue
            m=_pair(r['clean'],s['clean'],ri,si)
            if m is not None: pairs[i,j]=m
    @lru_cache(None)
    def solve(i,used):
        if i==len(rr): return 0.,()
        v,path=solve(i+1,used); best=(v,(-1,)+path)
        for j in range(len(ss)):
            if used>>j&1 or (i,j) not in pairs: continue
            v,path=solve(i+1,used|(1<<j)); v+=pairs[i,j]['similarity']
            if v>best[0]: best=(v,(j,)+path)
        return best
    order=solve(0,0)[1]
    return [pairs[i,j] if j>=0 else None for i,j in enumerate(order)], [j for j in order if j>=0]


def _visual_words(path, data):
    """Only native PDF words near drawing regions; bare numeric tokens are candidates."""
    if Path(path).suffix.lower()!='.pdf': return []
    try:
        with fitz.open(path) as doc:
            page=doc[0]; h,w=data['ink'].shape
            words=[]
            for x,y,X,Y,text,*_ in page.get_text('words'):
                if not re.fullmatch(r'[⌀ØøΦφ∅ÇRrCcС]?\s*\d+(?:[.,]\d+)?(?:°|mm|мм)?',text.strip()):continue
                box=(round((x-page.rect.x0)*w/page.rect.width),round((y-page.rect.y0)*h/page.rect.height),round((X-page.rect.x0)*w/page.rect.width),round((Y-page.rect.y0)*h/page.rect.height))
                cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
                if any(not v['spatial_candidate'] and v['box'][0]-25<=cx<=v['box'][2]+25 and v['box'][1]-30<=cy<=v['box'][3]+30 for v in data['views']):
                    words.append((box,text))
            return words[:150]
    except (OSError,ValueError,RuntimeError,IndexError):return []


def _word_owner(box, matches, side):
    cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
    candidates=[]
    for i,m in enumerate(matches):
        if not m or m['spatial']:continue
        a,b,A,B=m[side+'_box']
        dx=max(a-cx,0,cx-A);dy=max(b-cy,0,cy-B)
        if dx<=36 and dy<=40:candidates.append((dx*dx+dy*dy,i))
    return min(candidates)[1] if candidates else None


def _compare_patch(source, other, box, dx, dy):
    x,y,X,Y=box
    x-=3;y-=3;X+=3;Y+=3
    h,w=source.shape;H,W=other.shape
    if min(x,y,x+dx,y+dy)<3 or X>w or Y>h or X+dx+3>W or Y+dy+3>H:return None
    a=source[y:Y,x:X];best=0.
    if not np.any(a):return None
    for u in range(-2,3):
        for v in range(-2,3):
            b=other[y+dy+v:Y+dy+v,x+dx+u:X+dx+u]
            best=max(best,similarity(a,b,1))
    return round(best,4)


def _glyph_boxes(data,matches,side):
    # Disconnected small marks are candidates, not recognized digits. Compare
    # both ways to catch missing/extra annotations when no PDF text is available.
    n,_,stats,_=cv2.connectedComponentsWithStats(data['clean'],8)
    result=[]
    for x,y,w,h,area in stats[1:]:
        if not (6<=w<=42 and 9<=h<=42 and 15<=area<=400):continue
        box=(int(x),int(y),int(x+w),int(y+h))
        if _word_owner(box,matches,side) is not None:result.append(box)
        if len(result)>=200:break
    return result


def _dimension_evidence(r,s,matches,ref_path,stu_path):
    rw,sw=_visual_words(ref_path,r),_visual_words(stu_path,s)
    # Native words from both sides, when present, are compared by position as
    # well as visual appearance. No claim of numeric OCR on raster input.
    checks=[]; native_mismatch=[]; used=set()
    for box,text in rw:
        idx=_word_owner(box,matches,'reference')
        if idx is None:continue
        dx,dy=matches[idx]['shift']; q=_compare_patch(r['ink'],s['ink'],box,-dx,-dy)
        if q is not None:checks.append(dict(token=text,visual_similarity=q))
        if sw:
            cx,cy=(box[0]+box[2])/2-dx,(box[1]+box[3])/2-dy
            candidates=[(np.hypot((b[0]+b[2])/2-cx,(b[1]+b[3])/2-cy),j,t) for j,(b,t) in enumerate(sw) if j not in used]
            nearest=min(candidates,default=None)
            if nearest and nearest[0]<=max(18,.8*max(box[2]-box[0],box[3]-box[1])):
                _,j,t=nearest;used.add(j)
                if text.strip().replace(',','.')!=t.strip().replace(',','.'):
                    native_mismatch.append(dict(reference=text,student=t))
            else:native_mismatch.append(dict(reference=text,student=None))
    for j,(box,text) in enumerate(sw):
        idx=_word_owner(box,matches,'student')
        if idx is None:continue
        dx,dy=matches[idx]['shift'];q=_compare_patch(s['ink'],r['ink'],box,dx,dy)
        if q is not None and (not rw or j not in used):checks.append(dict(token=text,visual_similarity=q))
        if rw and j not in used:native_mismatch.append(dict(reference=None,student=text))
    glyph_checks=[]; reference_glyphs=_glyph_boxes(r,matches,'reference')
    student_glyphs=_glyph_boxes(s,matches,'student')
    # Extra isolated specks alone are not evidence of changed dimensions. If
    # the reference has no glyph candidates, cleanliness handles such noise.
    for source,other,side,sign,boxes in ((r,s,'reference',-1,reference_glyphs),(s,r,'student',1,student_glyphs if reference_glyphs else [])):
        for box in boxes:
            idx=_word_owner(box,matches,side)
            dx,dy=[sign*z for z in matches[idx]['shift']]
            q=_compare_patch(source['ink'],other['ink'],box,dx,dy)
            if q is not None:glyph_checks.append(q)
    return dict(method='native_word_region_visual_comparison' if checks else 'raster_glyph_candidates',reference_native_count=len(rw),student_native_count=len(sw),checks=checks,native_mismatches=native_mismatch,reference_glyph_candidates=len(reference_glyphs),student_glyph_candidates=len(student_glyphs),glyph_candidate_checks=len(glyph_checks),glyph_candidate_low_matches=sum(q<.78 for q in glyph_checks),glyph_candidate_mean=round(float(np.mean(glyph_checks)),4) if glyph_checks else None,review_required=True)


def _hatch(m):
    if m is None:return 0.
    # If thin strokes, gaps and contour are essentially identical, section
    # evidence is already matched; unstable Hough hatch counts must not lower it.
    if m['similarity']>=.985 and m['strict_similarity']>=.85:return 1.
    a,b=m['r'],m['s']
    rh,_,_=detect_hatch_region(255-a); sh,_,_=detect_hatch_region(255-b)
    if np.count_nonzero(rh)<120:
        return m['similarity'] if np.count_nonzero(sh)<120 else min(.5,m['similarity'])
    return min(m['similarity'],score_visible_section_15(rh,sh)[0]/15)


def _band(q,maximum):
    return round(float(np.clip(q,0,1))*maximum,2)


def evaluate_regions(ref_rgb,stu_rgb,reference_path,student_path,out_dir,run_id):
    r,s=_prepare(ref_rgb),_prepare(stu_rgb)
    if r is None or s is None:return None
    if len(r['views'])!=4 or sum(v['spatial_candidate'] for v in r['views'])!=1:return None
    # Different paper aspect ratios may indicate a crop or non-uniform stretch.
    ar=r['gray'].shape[1]/r['gray'].shape[0]; br=s['gray'].shape[1]/s['gray'].shape[0]
    if abs(ar/br-1)>.035:return None
    matches,used=_assign(r,s)
    orth=[m for m,v in zip(matches,r['views']) if not v['spatial_candidate']]
    iso=next(m for m,v in zip(matches,r['views']) if v['spatial_candidate'])
    quality=lambda m: m['similarity'] if m else 0.
    near=lambda m: bool(m and m['similarity']>=.985 and m['strict_similarity']>=.85 and m['size_ratio']>=.97)
    oq=sum(quality(m) for m in orth)/3; iq=quality(iso)
    matched_count=sum(m is not None and quality(m)>=.68 for m in orth)
    allq=sum(quality(m) for m in matches)/4
    frame_r,frame_s=r['sheet']['frame_box'],s['sheet']['frame_box']
    title_r,title_s=r['sheet']['title_box'],s['sheet']['title_box']
    frame_score=2. if frame_r and frame_s else 0.
    if frame_r and frame_s:
        rr=np.array(frame_r)/np.array([r['gray'].shape[1],r['gray'].shape[0]]*2);ss=np.array(frame_s)/np.array([s['gray'].shape[1],s['gray'].shape[0]]*2)
        if np.max(np.abs(rr-ss))>.035:frame_score=1.
    title_score=0.
    if title_r and title_s:
        title_score=1. if similarity(canonical(_crop(r['ink'],title_r,0)),canonical(_crop(s['ink'],title_s,0)),2)>=.85 else .5
    # Absolute translations are deliberately not penalized. Penalize changes in
    # relative layout, not a uniform shift of the entire construction.
    shifts=np.array([m['shift'] for m in matches if m is not None],dtype=float)
    spread=float(np.max(np.linalg.norm(shifts-np.median(shifts,axis=0),axis=1))) if len(shifts) else 0.
    placement=_band(allq*max(.3,1-spread/(.18*max(r['gray'].shape))),6)
    line_q=0.
    for m in matches:
        if m:
            # Tight similarity penalizes missing thin strokes even when broad
            # tolerance considers the outline similar.
            line_q+=(1. if near(m) else .65*m['similarity']+.35*m['strict_similarity'])/4
    dim=_dimension_evidence(r,s,matches,reference_path,student_path)
    dim_q=oq
    if dim['checks']:
        word_q=sum(c['visual_similarity'] for c in dim['checks'])/len(dim['checks'])
        low=sum(c['visual_similarity']<.82 for c in dim['checks'])
        dim_q=min(oq,.40*oq+.60*word_q,1-low/max(1,len(dim['checks'])))
    if dim['native_mismatches']:
        dim_q=min(dim_q,max(0.,1-len(dim['native_mismatches'])/max(1,dim['reference_native_count'],dim['student_native_count'])))
    if dim['glyph_candidate_checks']:
        # Candidates also include non-text marks; unlike native word evidence,
        # they are not permitted to zero the entire dimension criterion.
        dim_q=min(dim_q,1-.65*dim['glyph_candidate_low_matches']/dim['glyph_candidate_checks'])
    # Explicit native mismatches cannot be hidden by visual tolerance.
    annotations=compare_dimension_annotations(reference_path,student_path)
    if annotations['review_required']:
        mismatch=len(annotations['missing'])+len(annotations['extra'])
        dim_q=min(dim_q,max(0.,1-mismatch/max(2,len(annotations['reference']['values'])+len(annotations['student']['values']))))
    # Extra disconnected ink is not ignored by matching or by cleanliness.
    clean=s['clean'].copy()
    for m in matches:
        if m:
            x,y,X,Y=m['student_box']; clean[max(0,y-12):Y+12,max(0,x-12):X+12]=0
    total_ink=max(1,np.count_nonzero(s['clean'])); extra=float(np.count_nonzero(clean)/total_ink)
    clean_q=(1-min(1.,extra*3))*min(1.,allq+.3)
    scores=[frame_score+title_score,placement,_band(line_q,8),_band(dim_q,12),_band(matched_count/3,18),_band(sum(_hatch(m) for m in orth)/3,10),_band(iq,24),_band(_hatch(iso),15),_band(clean_q,4)]
    # Exact local pixel evidence is adequate for full points only for the
    # relevant criterion; no global perfect-match override.
    if all(near(m) for m in matches) and len(used)==len(s['views']) and extra<.015:
        if spread<=5:scores[1]=6.
        scores[2]=8.
        if all(near(m) for m in orth) and not annotations['review_required'] and not dim['native_mismatches'] and dim['glyph_candidate_low_matches']==0 and (not dim['checks'] or min(c['visual_similarity'] for c in dim['checks'])>=.90):scores[3]=12.
        scores[5]=10.
        scores[6]=24.
        scores[7]=15.
        scores[8]=4.
    # The preceding near-match rule is criterion-specific and requires every
    # region to be matched; numeric values are still explicitly unverified.
    comments=[
        ('Ramka konturi mos. ' if frame_score==2 else 'Ramka konturi to‘liq mosligi tasdiqlanmadi. ')+('Burchak shtampi konturi mos; ichidagi yozuvlar tekshirilmagan.' if title_score==1 else 'Burchak shtampi mosligi to‘liq tasdiqlanmadi.'),
        f'Ko‘rinishlar etalon bilan alohida moslashtirildi; nisbiy joylashuv siljishi {spread:.1f} piksel.',
        f'Chiziqlarning vizual mosligi {line_q:.0%}; standartga mutlaq muvofiqlik avtomatik tasdiqlanmaydi.',
        (f'{len(dim["checks"])} ta sonli yozuv sohasi tasvir bo‘yicha solishtirildi. ' if dim['checks'] else ('Mayda yozuvga o‘xshash belgilar vizual solishtirildi. ' if dim['glyph_candidate_checks'] else 'O‘lchamlar alohida ishonchli aniqlanmadi; ball ortogonal ko‘rinishlarning vizual mosligiga asoslangan. '))+(f'{len(dim["native_mismatches"])} ta PDF sonli yozuvi mos kelmadi. ' if dim['native_mismatches'] else '')+(f'{sum(c["visual_similarity"]<.82 for c in dim["checks"])} ta yozuv sohasi past moslik ko‘rsatdi. ' if any(c['visual_similarity']<.82 for c in dim['checks']) else '')+('Ayrim mayda belgilar mosligi past. ' if dim['glyph_candidate_low_matches'] else '')+('PDF matn qatlamida farq bor. ' if annotations['review_required'] else '')+'Rasterdagi son qiymatlari va haqiqiy o‘lchovlar qo‘lda tasdiqlanishi kerak.',
        f'Etalondagi 3 ta ortogonal ko‘rinishdan {matched_count} tasi ishonchli moslashtirildi.',
        'Qirqim va shtrix izlari etalondagi mos ortogonal ko‘rinishlar bilan taqqoslandi; qirqim talab qilinmagan sohalarga majburiy shtrix talabi qo‘yilmadi.',
        (f'Yaqqol tasvir alohida topildi; kontur va chiziqlar mosligi {iq:.0%}.' if iso else 'Etalondagi yaqqol tasvirga ishonchli mos soha topilmadi; o‘qituvchi tekshiruvi kerak.'),
        ('Yaqqol tasvirdagi qirqim va shtrix izlari etalon bilan solishtirildi.' if iso else 'Yaqqol tasvir moslashtirilmagani sabab qirqim bahosi tasdiqlanmadi.'),
        f'Mos sohalardan tashqarida taxminan {extra:.1%} siyoh pikseli qoldi; bu tozalikning vizual bahosi.'
    ]
    rows=[]; modules={}
    for criterion,key,score,comment in zip(ETALON_RUBRIC,MODULES,scores,comments):
        score=round(float(np.clip(score,0,criterion.max_score)),2)
        rows.append(dict(criterion=criterion.label,score=score,max_score=criterion.max_score,percent=round(100*score/criterion.max_score,2),comment=comment))
        modules[key]=dict(score=score,max_score=criterion.max_score,comment=comment)
    modules['projections_18']['debug']={'component_detector':{'used':True,'reference_count':3,'student_count':matched_count}}
    modules['dimension_12']['debug']=dim
    modules['frame_titleblock_3']['debug']={'reference':r['sheet'],'student':s['sheet']}
    modules['visible_view_24']['metrics']={'similarity':iq}
    modules['visible_view_24']['visible_box']=iso['student_box'] if iso else None
    modules['visible_section_15']['visible_box']=iso['student_box'] if iso else None
    modules['placement_6']['debug']={'relative_shift_spread_px':spread}
    modules['cleanliness_4']['metrics']={'unmatched_ink_ratio':extra}
    # Names come from the teacher's first-angle layout, never from an arbitrary
    # location of the student's region. Ambiguous layouts keep neutral 2D labels.
    rh,rw=r['gray'].shape
    role_data=analyze_projection_roles({'projection_infos':r['views'],'drawing_zone':(0,0,rw,rh)})
    role_names={}
    if not role_data['meta'].get('roles_ambiguous') and (role_data['meta'].get('role_geometry_score') or 0)>=.75:
        for key,name in (('front','FRONT'),('top','TOP'),('side','SIDE')):
            role=role_data['roles'].get(key)
            if role:role_names[tuple(role['box'])]=name
    # Mark original normalized student locations, not the rearranged reference.
    rgb=cv2.cvtColor(s['gray'],cv2.COLOR_GRAY2RGB)
    def safe_label(text,box,color):
        x,y,X,Y=box;H,W=s['gray'].shape
        (tw,th),base=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.60,2)
        for xx,yy in [(x,y-8),(x,y-36),(X-tw,y-8),(x,Y+th+10),(X+6,y+th+4)]:
            if xx<2 or yy-th<2 or xx+tw+3>=W or yy+base+3>=H:continue
            if np.count_nonzero(s['ink'][yy-th-2:yy+base+2,xx-2:xx+tw+2]):continue
            cv2.putText(rgb,text,(xx,yy),cv2.FONT_HERSHEY_SIMPLEX,.60,color,2,cv2.LINE_AA)
            break
    for m in matches:
        if m is None:continue
        x,y,X,Y=m['student_box'];q=m['similarity'];color=(0,150,0) if q>=.95 else (220,140,0) if q>=.68 else (220,0,0)
        cv2.rectangle(rgb,(x,y),(X-1,Y-1),color,2)
        name='3D' if m['spatial'] else role_names.get(tuple(m['reference_box']),'2D')
        m['role']=name
        safe_label(name+f' {q:.0%}',m['student_box'],color)
    for j,v in enumerate(s['views']):
        if j in used:continue
        x,y,X,Y=v['box'];cv2.rectangle(rgb,(x,y),(X-1,Y-1),(220,140,0),2)
        safe_label('UNMATCHED',v['box'],(220,140,0))
    path=_save_rgb_image(rgb,Path(out_dir)/f'{run_id}_diff_overlay.png')
    total=round(sum(row['score'] for row in rows),2)
    info=[{k:v for k,v in m.items() if k not in ('r','s')} if m else None for m in matches]
    details=dict(mode='etalon',scoring_version='etalon-v2.2-region-evidence-locked',grade_label=overall_grade_label(total),reference_file=str(reference_path),student_file=str(student_path),student_projections=matched_count,reference_projections=3,projection_boxes=[m['student_box'] for m in orth if m],visible_box=iso['student_box'] if iso else None,view_matching=dict(used=True,matches=info,reference_count=4,student_count=len(s['views'])),overlay_coordinate_system='student_normalized',frame_only=not bool(s['views']) and np.count_nonzero(s['clean'])<100,review_required=True,dimension_annotations=annotations,dimension_evidence=dim,sheet_evidence=dict(reference=r['sheet'],student=s['sheet']),reference_role_meta=role_data['meta'],modules=modules,artifacts={'diff_overlay':path},confidence_method='mean_view_similarity_not_calibrated_probability',confidence_score=round(allq,4),confidence_label='high' if allq>=.90 else 'medium' if allq>=.65 else 'low')
    return dict(total_score=total,details=_backend_json_safe(details),overlay_path=path,table_json=rows)

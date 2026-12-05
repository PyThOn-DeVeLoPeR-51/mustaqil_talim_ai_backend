"""Regression tests for the actual cross-format report and controlled negatives."""
from pathlib import Path
import cv2
import fitz
import numpy as np
import pytest
from app.ai.drawing_ai_v2 import DrawingEvaluationEngine, EvaluationMode, EvaluationRequest
from app.ai.etalon.region_compare import _prepare
from app.ai.etalon.reporting import _file_to_thr

FIXTURE = Path(__file__).parent / 'fixtures' / 'drawing_ai' / 'v22'
REF = FIXTURE / 'reference.jpg'
PDF = FIXTURE / 'student.pdf'

@pytest.fixture(scope='module', autouse=True)
def bounded_threads():
    previous=cv2.getNumThreads()
    cv2.setNumThreads(2)
    yield
    cv2.setNumThreads(previous)


def evaluate(student, tmp_path, reference=REF, mode=EvaluationMode.ETALON):
    return DrawingEvaluationEngine().evaluate(EvaluationRequest(mode=mode,student_path=student,reference_path=reference if mode is EvaluationMode.ETALON else None,output_dir=tmp_path/'results'))


def assert_comments(result):
    assert all(row.get('comment','').strip() for row in result.table_json)


def test_actual_jpeg_pdf(tmp_path):
    result=evaluate(PDF,tmp_path)
    assert result.total_score>=95
    assert result.details['student_projections']==3
    assert result.details['visible_box'] is not None
    assert result.details['review_required'] is True
    assert result.details['drawing_ai_v2']['engine_version']=='drawing-ai-v2.2.0'
    assert result.table_json[0]['score']>=2.5
    assert result.table_json[3]['score']>=11
    assert result.table_json[6]['score']>=23
    assert len(result.details['dimension_evidence']['checks'])==10
    assert_comments(result)
    assert Path(result.overlay_path).is_file()


def test_identical_jpeg(tmp_path):
    result=evaluate(REF,tmp_path)
    assert result.total_score>=98
    assert_comments(result)


def test_wrong_dimension(tmp_path):
    output=tmp_path/'wrong_dimension.pdf'
    with fitz.open(PDF) as doc:
        page=doc[0];word=next(w for w in page.get_text('words') if w[4]=='30')
        rect=fitz.Rect(word[:4]);page.add_redact_annot(rect,fill=(1,1,1))
        page.apply_redactions(images=0,graphics=0)
        page.insert_text((rect.x0,rect.y1-2),'80',fontsize=18)
        doc.save(output)
    for ref in (REF,PDF):
        result=evaluate(output,tmp_path,reference=ref)
        assert result.table_json[3]['score']<=11
        assert result.total_score<100
        assert result.details['review_required']
        assert_comments(result)
    assert result.details['dimension_evidence']['native_mismatches']


def remove_region(tmp_path, kind):
    rgb,_=_file_to_thr(REF);data=_prepare(rgb);h,w=data['gray'].shape
    img=cv2.imread(str(REF));H,W=img.shape[:2]
    if kind=='stamp':box=data['sheet']['title_box']
    elif kind=='spatial':box=next(v['box'] for v in data['views'] if v['spatial_candidate'])
    else:box=sorted([v['box'] for v in data['views'] if not v['spatial_candidate']],key=lambda b:b[0])[-1]
    x,y,X,Y=box
    img[max(0,int(y*H/h)-5):min(H,int(Y*H/h)+6),max(0,int(x*W/w)-5):min(W,int(X*W/w)+6)]=255
    path=tmp_path/f'{kind}.png';assert cv2.imwrite(str(path),img)
    return path


@pytest.mark.parametrize('kind,index,maximum',[('spatial',6,0),('orthogonal',4,12),('stamp',0,2)])
def test_missing_element(tmp_path,kind,index,maximum):
    result=evaluate(remove_region(tmp_path,kind),tmp_path)
    assert result.table_json[index]['score']<=maximum
    if kind=='spatial':assert result.table_json[7]['score']==0
    assert result.total_score<100
    assert_comments(result)


def test_independently_shifted_views(tmp_path):
    rgb,_=_file_to_thr(REF);data=_prepare(rgb);h,w=data['gray'].shape
    original=cv2.imread(str(REF));img=original.copy();H,W=img.shape[:2];patches=[]
    for v in data['views']:
        x,y,X,Y=v['box'];x,y,X,Y=int(x*W/w)-8,int(y*H/h)-8,int(X*W/w)+8,int(Y*H/h)+8
        patches.append((x,y,X,Y,original[y:Y,x:X].copy()));img[y:Y,x:X]=255
    for i,(x,y,X,Y,patch) in enumerate(patches):
        dx,dy=(17,-15) if i%2==0 else (-12,15)
        img[y+dy:Y+dy,x+dx:X+dx]=patch
    path=tmp_path/'shifted.png';assert cv2.imwrite(str(path),img)
    result=evaluate(path,tmp_path)
    assert result.total_score>=95
    assert result.table_json[6]['score']>=23


def test_blank_sheet(tmp_path):
    img=cv2.imread(str(REF));h,w=img.shape[:2]
    img[int(h*.06):int(h*.75),int(w*.08):int(w*.95)]=255
    path=tmp_path/'blank.png';assert cv2.imwrite(str(path),img)
    result=evaluate(path,tmp_path)
    assert result.total_score<=8
    assert result.details['student_projections']==0
    assert result.table_json[6]['score']==0


def test_optional_feedback_consistency(tmp_path):
    result=evaluate(REF,tmp_path,mode=EvaluationMode.OPTIONAL)
    assert result.details['role_meta']['has_isometric'] is True
    assert result.details['role_meta']['orthographic_count']==3
    assert result.table_json[0]['score']==15
    assert 'yaqqol tasvir aniqlandi' in result.table_json[0]['comment'].lower()
    assert 'Yaqqol tasvir topilmadi' not in str(result.details)
    assert_comments(result)

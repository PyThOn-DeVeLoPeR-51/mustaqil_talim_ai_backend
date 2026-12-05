from pathlib import Path
import cv2
import fitz
import numpy as np
from app.ai.common.views import direction_evidence, find_views, align_independent_views
from app.ai.common.dimension_annotations import compare_dimension_annotations, read_dimension_annotations


def test_single_diagonal_family_not_spatial():
    ink = np.zeros((240, 240), np.uint8)
    cv2.rectangle(ink, (15, 15), (225, 225), 255, 2)
    for k in range(45, 120, 15):
        cv2.line(ink, (20, k), (120, k+100), 255, 2)
    assert not direction_evidence(ink)['spatial_candidate']


def test_separate_nearby_views():
    ink = np.zeros((420, 600), np.uint8)
    cv2.rectangle(ink, (30, 40), (200, 180), 255, 2)
    cv2.rectangle(ink, (225, 40), (390, 180), 255, 2)
    views, _ = find_views(ink)
    assert len(views) == 2


def test_local_matching_fixture():
    p = Path(__file__).parent / 'fixtures' / 'drawing_ai'
    ref = cv2.imread(str(p/'reference.png'), cv2.IMREAD_GRAYSCALE)
    shifted = cv2.imread(str(p/'shifted.png'), cv2.IMREAD_GRAYSCALE)
    _, ref = cv2.threshold(ref, 170, 255, cv2.THRESH_BINARY)
    _, shifted = cv2.threshold(shifted, 170, 255, cv2.THRESH_BINARY)
    aligned, matching = align_independent_views(ref, shifted)
    assert matching['used']
    assert len(matching['matches']) >= 2
    assert np.count_nonzero(aligned != ref) < np.count_nonzero(shifted != ref)


def test_native_pdf_annotation_mismatch(tmp_path):
    paths = [tmp_path/'ref.pdf', tmp_path/'stu.pdf']
    for path, value in zip(paths, ['R20', 'R30']):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((120, 120), value)
            doc.save(path)
    evidence = compare_dimension_annotations(str(paths[0]), str(paths[1]))
    assert evidence['comparable'] and evidence['review_required']
    assert evidence['missing'] == ['R20'] and evidence['extra'] == ['R30']
    assert read_dimension_annotations('image.png')['status']=='raster_not_verified'

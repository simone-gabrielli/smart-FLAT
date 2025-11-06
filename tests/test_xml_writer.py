from smart_flat.xml_writer import Annotation, write_dataset, read_dataset
import os


def test_write_and_read_dataset(tmp_path):
    xml_path = tmp_path / "dataset.xml"
    # Two dummy images
    ann1 = Annotation(
        file=str(tmp_path / "img1.jpg"),
        box=(10, 20, 100, 80),
        parts=[(i, i + 1) for i in range(68)],
        z=[float(i) for i in range(68)],
    )
    ann2 = Annotation(
        file=str(tmp_path / "img2.png"),
        box=(5, 5, 50, 50),
        parts=[(2 * i, 2 * i + 1) for i in range(68)],
        z=[0.1 * i for i in range(68)],
    )
    write_dataset(str(xml_path), [ann1, ann2])

    data = read_dataset(str(xml_path))
    assert os.path.abspath(ann1.file) in data
    assert os.path.abspath(ann2.file) in data
    r1_list = data[os.path.abspath(ann1.file)]
    r2_list = data[os.path.abspath(ann2.file)]
    assert len(r1_list) == 1 and len(r2_list) == 1
    r1 = r1_list[0]
    assert len(r1.parts) == 68
    assert r1.parts[0] == (0, 1)
    # Depth roundtrip
    assert r1.z is not None
    assert abs(r1.z[10] - 10.0) < 1e-6
    r2 = r2_list[0]
    assert r2.parts[67] == (2 * 67, 2 * 67 + 1)
    assert r2.z is not None
    assert abs(r2.z[5] - 0.5) < 1e-6

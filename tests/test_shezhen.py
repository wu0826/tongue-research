"""Dataset-format validation without training or inferring clinical negatives."""
import tempfile
import unittest
import json
from pathlib import Path

from datasets.shezhen import compare_objects, positive_class_names, read_voc, read_yolo, select_groups_exact, valid_bbox


class ShezhenTests(unittest.TestCase):
    def test_boxes_are_finite_positive_and_in_image(self):
        self.assertTrue(valid_bbox([1, 2, 8, 7], 10, 10))
        self.assertFalse(valid_bbox([1, 2, 0, 7], 10, 10))
        self.assertFalse(valid_bbox([1, 2, float('nan'), 7], 10, 10))
        self.assertFalse(valid_bbox([-5, 2, 8, 7], 10, 10))

    def test_yolo_and_voc_preserve_native_id_and_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            txt = root / 'sample.txt'
            txt.write_text('9 0.5 0.5 0.6 0.4\n')
            self.assertEqual(read_yolo(txt, 100, 100), [(9, [20., 30., 60., 40.])])
            xml = root / 'sample.xml'
            xml.write_text('<annotation><filename>a.jpg</filename><object><name>9</name><bndbox>'
                           '<xmin>20</xmin><ymin>30</ymin><xmax>80</xmax><ymax>70</ymax>'
                           '</bndbox></object></annotation>')
            filename, objects = read_voc(xml)
            self.assertEqual(filename, 'a.jpg')
            self.assertTrue(compare_objects(read_yolo(txt, 100, 100), objects))

    def test_format_comparison_is_order_independent_and_checks_classes(self):
        left = [(7, [1, 2, 3, 4]), (9, [10, 20, 30, 40])]
        self.assertTrue(compare_objects(left, list(reversed(left))))
        self.assertFalse(compare_objects(left, [(7, [1, 2, 3, 4]), (10, [10, 20, 30, 40])]))
        self.assertFalse(compare_objects(left, [(7, [1, 2, 3, 4]), (9, [10, 20, 100, 40])]))

    def test_positive_projection_excludes_ambiguous_ids_and_never_makes_negatives(self):
        objects = [(9, [0, 0, 1, 1]), (19, [0, 0, 1, 1]), (9, [1, 1, 1, 1])]
        result = positive_class_names(objects, {9: 'baitaishe', 10: 'huangtaishe', 19: 'xinfeiao'}, range(18))
        self.assertEqual(result, ['baitaishe'])
        self.assertNotIn('huangtaishe', result)

    def test_selection_is_exact_reproducible_and_preserves_near_image_groups(self):
        rows = [{'sample_id': str(index), 'group_id': str(index if index != 1 else 0),
                 'consensus_positive_names': json.dumps(['white' if index % 2 else 'yellow'])}
                for index in range(60)]
        first = select_groups_exact(rows, 17)
        self.assertEqual(first, select_groups_exact(rows, 17))
        self.assertEqual(len(first), 17)
        selected = {row['sample_id'] for row in first}
        self.assertEqual('0' in selected, '1' in selected)
        with self.assertRaisesRegex(ValueError, 'Insufficient eligible'):
            select_groups_exact(rows, 61)


if __name__ == '__main__':
    unittest.main()

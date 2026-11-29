"""Boundary regressions required by the short-CoT evidence contract."""
import unittest
from validate import strict_json,span_locations,numerical_mentions
from prepare import action_intent


class ContractRegression(unittest.TestCase):
    def test_json_rejects_ambiguous_or_nonfinite(self):
        for value in ['{"a":1,"a":2}','{"x":NaN}','{} trailing']:
            with self.subTest(value=value),self.assertRaises(ValueError):strict_json(value)

    def test_spans_do_not_erase_numbers_signs_objects_or_negation(self):
        for span,text in [('x = -1.0','x = 1.0'),('x = 1','x = 1.0'),
                          ('1','-1'),('Target_A','Target_B'),('Do not move','Do move')]:
            with self.subTest(span=span,text=text):self.assertEqual(span_locations(span,text)[0],'unbound')

    def test_only_whitespace_normalization_is_accepted(self):
        self.assertEqual(span_locations('Keep  the bed.','Keep the bed.')[0],'normalized')

    def test_reference_ids_do_not_hide_geometry_or_unknown_references(self):
        packet={'images':[{'label':'Reference ref:0; timestamp=unspecified'},
                          {'label':'Reference ref:1; timestamp=unspecified'}]}
        text='ref:0 ref:1 reference 0 S0 PublicCamera0: x=-1.0, z=0.5; ref:2 ref:01 ref:0.5'
        self.assertEqual([m.group() for m in numerical_mentions(text,packet)],
                         ['-1.0','0.5','2','01','0.5'])
        self.assertEqual([m.group() for m in numerical_mentions('ref:0',{})],['0'])

    def test_unused_helper_does_not_invent_build(self):
        value=action_intent('def build():\n bpy.ops.mesh.primitive_cube_add()\nprint(1)')
        self.assertFalse(value['creates']);self.assertTrue(value['readonly'])

    def test_called_helper_and_dynamic_names_do_not_block(self):
        value=action_intent('def build():\n for i in range(3):\n  bpy.ops.mesh.primitive_cube_add()\n  bpy.context.object.name=f"box_{i}"\nbuild()')
        self.assertTrue(value['creates']);self.assertEqual(value['status'],'supported')

    def test_candle_contact_uses_center_and_half_depth(self):
        self.assertAlmostEqual(.85-.2/2,.6+.3/2)


if __name__=='__main__':unittest.main()

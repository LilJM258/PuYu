import json
import unittest
from unittest.mock import Mock
from inference.annotations import resolve_annotations, generate_annotations
from web.presentation import annotated_original

def item(quote, category='error'):
    return dict(quote=quote, kind='grammar' if category=='error' else category,
                reason='具体原因', suggestion=quote+' fixed' if category=='error' else '')

class AnnotationTests(unittest.TestCase):
    def test_grounding_rejects_invented_ambiguous_and_overlapping_quotes(self):
        essay='😀 Bad verb. Same. Same. Strong link.'
        marks, rejected=resolve_annotations(essay,dict(annotations=[item('Bad verb'),item('Bad'),item('Same'),item('absent'),item('Strong link','strength')]))
        self.assertEqual(len(marks),2)
        self.assertEqual(len(rejected),3)
        self.assertEqual(essay[marks[0]['start']:marks[0]['end']], 'Bad verb')

    def test_escaping_and_three_distinct_categories(self):
        essay='<bad> optional strong'
        marks,_=resolve_annotations(essay,dict(annotations=[item('<bad>'),item('optional','improvement'),item('strong','strength')]))
        html=annotated_original(essay,marks,dict(completed_chunks=1,total_chunks=1,generation_seconds=2))
        self.assertNotIn('<bad>',html)
        for category in ('error','improvement','strength'):
            self.assertIn('annotation-'+category,html)

    def test_partial_chunk_failure_keeps_successes_and_original_offsets(self):
        essay=('A short sentence. '*120)+'Final phrase.'
        model=Mock()
        def generate(prompt,*args,**kwargs):
            if 'Final phrase.' in prompt:
                return json.dumps(dict(annotations=[item('Final phrase.','strength')])),dict(hit_output_limit=False,stopped_early=False)
            return '{',dict(hit_output_limit=True,stopped_early=False)
        model.generate.side_effect=generate
        tokenizer=Mock(); tokenizer.apply_chat_template.side_effect=lambda messages,**kwargs:messages[0]['content']
        result=generate_annotations(essay,tokenizer,model,dict(inference_engine='llama_cpp',max_time_seconds=60,max_new_tokens={}))
        self.assertEqual(result['status'],'partial')
        self.assertEqual(essay[result['annotations'][0]['start']:result['annotations'][0]['end']],'Final phrase.')
        self.assertTrue(result['errors'])

    def test_empty_is_valid_and_bad_structure_is_not(self):
        self.assertEqual(resolve_annotations('Fine.',dict(annotations=[])),([],[]))
        with self.assertRaises(ValueError): resolve_annotations('Fine.',dict(annotations='wrong'))

    def test_off_topic_and_punctuation_cannot_be_red(self):
        essay='Bananas are yellow. However students learn online.'
        irrelevant=dict(quote='Bananas are yellow.',kind='content',
                        reason='与文章主题无关',suggestion='Students learn online.')
        punctuation=dict(quote='However students',kind='grammar',
                        reason='建议加逗号',suggestion='However, students')
        marks,rejected=resolve_annotations(essay,dict(annotations=[irrelevant,punctuation]))
        self.assertEqual(marks,[])
        self.assertEqual(len(rejected),2)
        irrelevant['kind']='improvement'
        marks,_=resolve_annotations(essay,dict(annotations=[irrelevant]))
        self.assertEqual(marks[0]['category'],'improvement')

    def test_clear_spelling_and_agreement_have_red_with_real_replacements(self):
        essay='Students prefers classes becuase they enjoy learning.'
        claims=[dict(quote='Students prefers',kind='grammar',
                     reason='复数主语要求动词原形',suggestion='Students prefer'),
                dict(quote='becuase',kind='spelling',
                     reason='because拼写错误',suggestion='because')]
        marks,rejected=resolve_annotations(essay,dict(annotations=claims))
        self.assertEqual(len(marks),2)
        self.assertFalse(rejected)

    def test_inflection_does_not_prove_a_spelling_error(self):
        marks,rejected=resolve_annotations('My cousin owns three bicycles.',dict(annotations=[
            dict(quote='owns',kind='spelling',reason='Incorrect spelling of own',suggestion='own')]))
        self.assertEqual(marks,[])
        self.assertEqual(len(rejected),1)

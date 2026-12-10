import json
import unittest
from unittest.mock import Mock, patch
from inference.annotations import resolve_annotations, generate_annotations
from inference.annotation_rules import red_from_correction, choose_highlights
from web.presentation import annotated_original


def optional(quote,kind='strength',suggestion=''):
    return dict(quote=quote,kind=kind,reason='该短语形成明确的因果或对比联系',suggestion=suggestion)


class AnnotationTests(unittest.TestCase):
    def test_sentence_correction_marks_only_changed_error_tokens(self):
        essay='Many students prefers online lessons becuase they save time.'
        corrected='Many students prefer online lessons because they save time.'
        marks,_=red_from_correction(essay,corrected)
        self.assertEqual([m['quote'] for m in marks],['prefers','becuase'])
        self.assertEqual([m['suggestion'] for m in marks],['prefer','because'])
        self.assertTrue(all(essay[m['start']:m['end']]==m['quote'] for m in marks))

    def test_valid_words_dialects_synonyms_and_optional_rewrites_are_not_red(self):
        for before,after in [('My cousin owns bicycles.','My cousin own bicycles.'),
                             ('It is proved useful.','It is proven useful.'),
                             ('They may study at home.','They could study at home.'),
                             ('They practise teamwork.','They practice teamwork.'),
                             ('They meet roadblocks.','They meet obstacles.')]:
            with self.subTest(before=before):
                marks,_=red_from_correction(before,after)
                self.assertEqual(marks,[])

    def test_clear_agreement_and_article_errors_are_local(self):
        marks,_=red_from_correction('Every teacher have experience. They likes books. We ate a apple.',
                                   'Every teacher has experience. They like books. We ate an apple.')
        self.assertEqual([m['quote'] for m in marks],['have','likes','a'])

    def test_wrong_subject_rewrite_is_not_accepted_as_a_local_grammar_fix(self):
        marks,_=red_from_correction('She go to school every day.','They go')
        self.assertEqual(marks,[])

    def test_modals_and_existing_auxiliaries_are_not_given_extra_s(self):
        for before,after in [('He can learn.','He cans learn.'),('She may study.','She mays study.'),
                             ('He are here.','He ares here.')]:
            with self.subTest(before=before):
                marks,_=red_from_correction(before,after)
                self.assertEqual(marks,[])

    def test_optional_tense_and_variable_pronunciation_do_not_prove_an_error(self):
        for before,after in [('She read books.','She reads books.'),('He cut paper.','He cuts paper.'),
                             ('It was an historic event.','It was a historic event.'),
                             ('He gave a eulogy.','He gave an eulogy.')]:
            with self.subTest(before=before):
                marks,_=red_from_correction(before,after)
                self.assertEqual(marks,[])

    def test_modal_question_subject_is_not_mistaken_for_a_verb(self):
        marks,_=red_from_correction('Can cars replace buses?','Can car replace buses?')
        self.assertEqual(marks,[])
        marks,_=red_from_correction('They can goes home.','They can go home.')
        self.assertEqual([m['quote'] for m in marks],['goes'])

    def test_repeated_words_get_correct_absolute_positions(self):
        essay='They have books. Every teacher have books.'
        marks,_=red_from_correction(essay,'They have books. Every teacher has books.')
        self.assertEqual(len(marks),1)
        self.assertEqual(marks[0]['start'],essay.rfind('have'))

    def test_punctuation_case_and_format_only_changes_are_not_red(self):
        marks,_=red_from_correction('however students learn ONLINE.','However, students learn online.')
        self.assertEqual(marks,[])

    def test_missing_dictionary_disables_spelling_approval(self):
        with patch('inference.annotation_rules.dictionary',return_value={}):
            marks,_=red_from_correction('It is importent.','It is important.')
        self.assertEqual(marks,[])

    def test_model_cannot_directly_designate_a_red_error(self):
        raw=dict(annotations=[dict(quote='Bananas are yellow.',kind='grammar',reason='偏题',suggestion='Students learn online.')])
        marks,rejected=resolve_annotations('Bananas are yellow.',raw)
        self.assertEqual(marks,[])
        self.assertEqual(len(rejected),1)

    def test_optional_quote_is_narrowed_without_guessing_repeated_position(self):
        essay='This approach is very good for students. Another approach helps.'
        marks,_=resolve_annotations(essay,dict(annotations=[optional('This approach is very good for students.','improvement','This approach is beneficial for students.')]))
        self.assertEqual(marks[0]['quote'],'very good')
        self.assertEqual(essay[marks[0]['start']:marks[0]['end']],'very good')
        marks,rejected=resolve_annotations('Same. Same.',dict(annotations=[optional('Same.')]))
        self.assertFalse(marks);self.assertTrue(rejected)

    def test_density_cap_keeps_full_sentence_praise_out_of_colored_body(self):
        essay='First effective phrase. Second effective phrase. Third effective phrase. Fourth effective phrase.'
        candidates=[]
        for q in ['First effective phrase.','Second effective phrase.','Third effective phrase.','Fourth effective phrase.']:
            s=essay.index(q);candidates.append(dict(start=s,end=s+len(q),quote=q,category='strength',note='有具体表达依据'))
        marks,notes=choose_highlights(essay,candidates)
        self.assertLessEqual(sum(len(m['quote'].split()) for m in marks),int(len(essay.split())*.25))
        self.assertTrue(notes)

    def test_generic_correctness_is_not_a_strength(self):
        raw=dict(annotations=[dict(quote='Students learn online.',kind='strength',reason='This sentence is grammatically correct.',suggestion='')])
        marks,rejected=resolve_annotations('Students learn online.',raw)
        self.assertFalse(marks);self.assertTrue(rejected)

    def test_metaphor_in_a_whole_sentence_is_anchored_to_a_short_phrase(self):
        essay='Books open the door to knowledge for young readers.'
        marks,_=resolve_annotations(essay,dict(annotations=[optional(essay)]))
        self.assertEqual(marks[0]['quote'],'open the door')
        self.assertEqual(essay[marks[0]['start']:marks[0]['end']],'open the door')

    def test_html_escapes_quotes_notes_and_uncolored_suggestions(self):
        essay='<script>bad</script> rather than repeat'
        marks,_=resolve_annotations(essay,dict(annotations=[optional('rather than repeat')]))
        html=annotated_original(essay,marks,dict(completed_chunks=1,total_chunks=1,generation_seconds=1,
             notes=[dict(quote='<script>bad</script>',note='<img onerror=x>',display_reason='长度限制')]))
        self.assertNotIn('<script>',html)
        self.assertNotIn('<img onerror',html)
        self.assertIn('其他建议',html)

    def test_valid_shared_correction_is_reused_without_another_proofread_call(self):
        model=Mock();model.generate.return_value=(' {"annotations": []}',dict(hit_output_limit=False,stopped_early=False))
        tok=Mock();tok.apply_chat_template.return_value='prompt'
        r=generate_annotations('She go to school.',tok,model,dict(inference_engine='llama_cpp',max_time_seconds=60,max_new_tokens={}),corrected_text='She goes to school.')
        self.assertEqual(model.generate.call_count,1)
        self.assertEqual(r['proofread_calls'],0)
        self.assertEqual([m['quote'] for m in r['annotations']],['go'])

    def test_annotation_without_shared_correction_has_explicit_proofread_stage(self):
        model=Mock();metrics=dict(hit_output_limit=False,stopped_early=False)
        model.generate.side_effect=[(json.dumps(dict(corrected_text='Education is important.')),metrics),('{"annotations":[]}',metrics)]
        tok=Mock();tok.apply_chat_template.return_value='prompt'
        r=generate_annotations('Education is importent.',tok,model,dict(inference_engine='llama_cpp',max_time_seconds=60,max_new_tokens={}))
        self.assertEqual(r['proofread_calls'],1)
        self.assertEqual(r['annotations'][0]['quote'],'importent')

    def test_failed_style_stage_keeps_verified_red_and_empty_is_explained(self):
        model=Mock();model.generate.side_effect=ValueError('模型输出失败')
        tok=Mock();tok.apply_chat_template.return_value='prompt'
        config=dict(inference_engine='llama_cpp',max_time_seconds=60,max_new_tokens={})
        r=generate_annotations('She go.',tok,model,config,corrected_text='She goes.')
        self.assertEqual(r['status'],'partial');self.assertEqual(r['annotations'][0]['quote'],'go')
        r=generate_annotations('They learn.',tok,model,config,corrected_text='They learn.')
        self.assertFalse(r['annotations']);self.assertIn('失败',r['empty_reason'])

    def test_empty_is_valid_but_bad_structure_is_not(self):
        self.assertEqual(resolve_annotations('Fine.',dict(annotations=[])),([],[]))
        with self.assertRaises(ValueError):resolve_annotations('Fine.',dict(annotations='wrong'))

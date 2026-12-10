"""Conservative, local red marks from corrections; style never proves an error."""
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
from inference.context import WORD_PATTERN


@lru_cache(maxsize=1)
def dictionary():
    path = Path(__file__).with_name('resources') / 'en-spelling.json.gz'
    # Missing resources disable spelling red marks, never approve everything.
    if not path.is_file():
        return {}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def edit_distance(a, b):
    previous = list(range(len(b)+1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(left != right)))
        previous = current
    return previous[-1]


SINGULAR = {'he','she','it','everyone','someone','anyone','nobody'}
PLURAL = {'they','we','you','people','children','students','teachers','parents','workers',
          'employees','users','schools','companies','cars','vehicles','lessons','classes','books'}
NOUNS = {'teacher','student','parent','child','person','worker','employee','user','school',
         'company','car','vehicle','lesson','book','government','reader','writer','cousin'}
MODALS = {'can','could','may','might','must','should','will','would'}
NO_THIRD_PERSON_INFLECTION = MODALS | {'is','are','am','was','were','has','does','did'}
VALID_VARIANTS = {'practise','practice','proved','proven','colour','color','favourite','favorite'}
# A frequency dictionary is not a POS tagger. Only these unambiguous, common
# present-tense lemmas can establish the local agreement rule. Invariant past
# forms (read, cut, put, etc.) deliberately stay out: changing tense is optional.
AGREEMENT_VERBS = set('like prefer work go learn study teach write help make take need want live play think believe feel enjoy use give save know own allow offer provide support improve increase decrease reduce create develop become bring choose find understand explain show keep mean lead encourage require include contain depend affect cause happen seem appear look consider decide suggest agree disagree expect receive achieve protect remember understand solve prevent spend buy sell try change remain'.split())
AN_WORDS = set('apple orange idea example experience issue essay answer argument opinion opportunity object option approach effect effort error important interesting umbrella uncle unusual urgent hour honest honor'.split())
A_WORDS = set('book car teacher student school course computer lesson problem person chance choice reason result solution point useful unique university user one union united european'.split())


def subject_number(text, position):
    prefix = re.split(r'[.!?;\n]', text[:position])[-1].strip()
    words = [m.lower() for m in WORD_PATTERN.findall(prefix)]
    if len(words) == 1:
        return 'singular' if words[0] in SINGULAR or words[0] in NOUNS else 'plural' if words[0] in PLURAL else None
    if len(words) == 2:
        determiner, noun = words
        if noun in NOUNS and determiner in {'every','each','a','the','my','our','your','his','her','this','that'}:
            return 'singular'
        if noun in PLURAL and determiner in {'many','some','all','several','the','my','our','your','these','those'}:
            return 'plural'
    # No guessing through prepositional/relative clauses, coordination or conditionals.
    return None


def third_person(verb):
    if verb in {'have','do','be'}:
        return {'have':'has','do':'does','be':'is'}[verb]
    if verb.endswith('y') and len(verb)>1 and verb[-2] not in 'aeiou':
        return verb[:-1]+'ies'
    return verb+'es' if verb.endswith(('s','sh','ch','x','z','o')) else verb+'s'


def correct_article(word):
    word = word.lower()
    return 'an' if word in AN_WORDS else 'a' if word in A_WORDS else None


def grammar_rule(essay, tokens, index, old, new):
    previous = tokens[index-1].group().lower() if index else ''
    number = subject_number(essay, tokens[index].start())
    if number:
        target = ({'are':'is','were':'was','have':'has','do':'does'}.get(old) if number=='singular'
                  else {'is':'are','was':'were','has':'have','does':'do'}.get(old))
        if target == new:
            return '主语与动词的单复数形式不一致'
        if (number=='singular' and old in AGREEMENT_VERBS and old not in NO_THIRD_PERSON_INFLECTION
                and dictionary().get(old,0)>=10 and dictionary().get(new,0)>=10 and third_person(old)==new):
            return '单数第三人称主语对应的现在时动词需要相应词尾'
        if (number=='plural' and new in AGREEMENT_VERBS and new not in NO_THIRD_PERSON_INFLECTION
                and dictionary().get(old,0)>=10 and dictionary().get(new,0)>=10 and third_person(new)==old):
            return '复数或you/we/they作主语时，此处不使用第三人称单数词尾'
    modal_subject = subject_number(essay, tokens[index-1].start()) if index else None
    before_modal = re.split(r'[.!?;\n]', essay[:tokens[index-1].start()])[-1].strip().lower() if index else ''
    explicit_modal_subject = modal_subject is not None or before_modal == 'i'
    if previous in MODALS and explicit_modal_subject and (old,new) in {('has','have'),('is','be'),('are','be')}:
        return '情态动词后使用动词原形'
    if (previous in MODALS and explicit_modal_subject and new in AGREEMENT_VERBS
            and dictionary().get(new,0)>=10 and third_person(new)==old):
        return '情态动词后使用动词原形'
    if old in {'a','an'} and new in {'a','an'} and index+1<len(tokens):
        following=tokens[index+1].group()
        if following.islower() and dictionary().get(following.lower(),0)>=10 and correct_article(following)==new:
            return '不定冠词应与后面词语的起始读音相符'
    return None


def red_from_correction(essay, corrected):
    """Color changed tokens only, after independent spelling/agreement checks.

    The correction is evidence of a candidate, not evidence that it is correct.
    Unknown or optional grammatical rewrites stay uncolored.
    """
    before=list(WORD_PATTERN.finditer(essay)); after=list(WORD_PATTERN.finditer(corrected))
    a=[m.group().lower() for m in before];b=[m.group().lower() for m in after]
    matcher=SequenceMatcher(None,a,b,autojunk=False)
    accepted,rejected=[],[]
    if len(a)>=8 and sum(size for _,_,size in matcher.get_matching_blocks())/len(a)<.6:
        return [],[dict(reason='纠正文本改写或缺失过多，不能可靠证明局部错误')]
    for tag,i,j,k,l in matcher.get_opcodes():
        if tag=='equal':continue
        if i==j:
            # A missing progressive auxiliary has a short, identifiable anchor.
            if l-k==1 and i<len(before) and b[k] in {'is','are','am'}:
                number=subject_number(essay,before[i].start())
                if before[i].group().lower().endswith('ing') and ((number=='singular' and b[k]=='is') or (number=='plural' and b[k]=='are')):
                    start,end=before[i].span();quote=essay[start:end]
                    accepted.append(dict(start=start,end=end,quote=quote,category='error',error_type='grammar',
                        reason='进行时结构缺少相应的be动词',suggestion=b[k]+' '+quote,
                        note='进行时结构缺少相应的be动词；建议：'+b[k]+' '+quote,verification='local_grammar_rule'))
                    continue
            rejected.append(dict(reason='插入改写未通过保守语法规则',original='',suggestion=' '.join(b[k:l])))
            continue
        start,end=before[i].start(),before[j-1].end()
        quote=essay[start:end];suggestion=corrected[after[k].start():after[l-1].end()] if k<l else ''
        kind,reason=None,None
        if j-i==l-k==1:
            old,new=a[i],b[k]
            reason=grammar_rule(essay,before,i,old,new)
            if reason:kind='grammar'
            elif (old.isalpha() and new.isalpha() and len(old)>=3 and old not in VALID_VARIANTS
                    and old not in dictionary() and dictionary().get(new,0)>=10
                    and 0<edit_distance(old,new)<=2 and not before[i].group().isupper()):
                prefix=essay[:start].rstrip()
                if before[i].group().islower() or not prefix or prefix[-1:] in '.!?\n':
                    kind,reason='spelling','该词未见于离线常用词表，近似的正确拼写可核验'
        if kind:
            accepted.append(dict(start=start,end=end,quote=quote,category='error',error_type=kind,
                reason=reason,suggestion=suggestion,note=reason+'；建议：'+suggestion,
                verification='local_spelling_dictionary' if kind=='spelling' else 'local_grammar_rule'))
        else:
            rejected.append(dict(reason='未通过明确拼写/语法规则，可能是润色、改写或不确定变化，不标红',original=quote,suggestion=suggestion))
    return accepted,rejected


def choose_highlights(essay, candidates):
    """Keep red evidence; spend a small, explicit budget on optional emphasis."""
    selected,notes=[],[]
    counts={'improvement':0,'strength':0}
    total=max(1,len(WORD_PATTERN.findall(essay)))
    used=0
    for mark in sorted(candidates,key=lambda x:({'error':0,'improvement':1,'strength':2}[x['category']],x['start'])):
        if any(mark['start']<m['end'] and mark['end']>m['start'] for m in selected):
            if mark['category']!='error':notes.append(dict(**mark,display_reason='与已显示的错误位置重叠，建议仅列出'))
            continue
        count=len(WORD_PATTERN.findall(mark['quote']))
        if mark['category']!='error':
            limit=3 if mark['category']=='improvement' else 2
            left=essay[:mark['start']].rstrip()
            whole_sentence=(not left or left[-1:] in '.!?') and mark['quote'].rstrip().endswith(('.', '!', '?'))
            if whole_sentence or count>8 or counts[mark['category']]>=limit or used+count>int(total*.25):
                notes.append(dict(**mark,display_reason='短语长度或可选标注密度超过上限，仅列出建议'))
                continue
            counts[mark['category']]+=1;used+=count
        selected.append(mark)
    return sorted(selected,key=lambda x:x['start']),notes

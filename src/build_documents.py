"""Build status or measured-result PDFs. Refuses software-fixture research results."""
from pathlib import Path
import csv,json,os
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
RESULTS=Path(os.environ.get('SANAD_RESULTS_DIR',str(ROOT/'results')))
TEAM='D01 New Team 1'
MEMBERS=[('Youssef Mohamed Amin Mohamed Ahmed Amin','202304504'),('Amr Khaled Said Ahmed Wedn','202301964'),('Mohamed Mahmoud Adel Higazy','202303750'),('Ziad Ibrahim Mohamed Abdelaziz Mohamed','202303097')]
NAVY='#14283f';TEAL='#087f82';MUTED='#5a6a7b';WHITE='#ffffff';PAPER='#f8fafc'
def font(size,bold=False):
    names=([r'C:\Windows\Fonts\segoeuib.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'] if bold else [r'C:\Windows\Fonts\segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'])
    for name in names:
        if Path(name).exists():return ImageFont.truetype(name,size)
    return ImageFont.load_default(size=size)
def wrap(text,f,width):
    output=[]
    for paragraph in str(text).split('\n'):
        line=''
        for word in paragraph.split():
            if f.getlength((line+' '+word).strip())>width and line:output.append(line);line=word
            else:line=(line+' '+word).strip()
        output.append(line)
    return output
class Page:
    def __init__(self,title,number,total,status='IMPLEMENTATION REPORT · MEASURED SANAD RESULTS'):
        self.image=Image.new('RGB',(1240,1754),PAPER);self.d=ImageDraw.Draw(self.image);self.y=210
        self.d.rectangle((0,0,1240,14),fill=TEAL)
        self.d.text((75,48),'AI407  /  ARABIC NEWS CLASSIFIER & SUMMARIZER',font=font(20,True),fill=TEAL)
        self.d.text((75,96),title,font=font(36,True),fill=NAVY)
        self.d.text((75,159),status,font=font(17,True),fill='#966019')
        self.d.line((75,1665,1165,1665),fill='#d7e2e9',width=2)
        self.d.text((75,1690),TEAM+'  |  12 December 2026',font=font(17),fill=MUTED)
        self.d.text((1080,1690),f'{number:02d} / {total:02d}',font=font(17),fill=MUTED)
    def p(self,text,size=24,color=NAVY):
        f=font(size)
        for line in wrap(text,f,1090):self.d.text((75,self.y),line,font=f,fill=color);self.y+=int(size*1.46)
        self.y+=18;self.check()
    def h(self,text):
        self.y+=9;self.d.text((75,self.y),text,font=font(27,True),fill=TEAL);self.y+=48;self.check()
    def table(self,headers,rows,widths=None,size=20,padding=24):
        widths=widths or [1090//len(headers)]*len(headers)
        for ri,row in enumerate([headers]+rows):
            f=font(size,ri==0);cells=[wrap(str(value),f,w-24) for value,w in zip(row,widths)];height=max(len(c) for c in cells)*(size+10)+padding
            self.d.rectangle((75,self.y,1165,self.y+height),fill=NAVY if ri==0 else ('#e9f2f4' if ri%2 else '#ffffff'));x=75
            for lines,w in zip(cells,widths):
                for j,line in enumerate(lines):self.d.text((x+12,self.y+10+j*(size+10)),line,font=f,fill=WHITE if ri==0 else NAVY)
                x+=w
            self.y+=height
        self.y+=25;self.check()
    def check(self):
        if self.y>1635:raise ValueError(f'Page overflow: {self.y}')
def read_csv(name):
    p=RESULTS/name
    if not p.exists():return []
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def read_json(name):
    p=RESULTS/name
    return json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else None
def save_pdf(path,pages):
    path.parent.mkdir(parents=True,exist_ok=True)
    pages[0].save(path,'PDF',resolution=150,save_all=True,append_images=pages[1:],title=path.stem,author=TEAM)

def chart(page,path,height=460):
    image=Image.open(path).convert('RGB')
    image.thumbnail((1090,height))
    page.image.paste(image,(75+(1090-image.width)//2,page.y));page.y+=image.height+22;page.check()
def f(value):return f"{float(value):.4f}"
def pm(row,key):return f"{float(row[key+'_mean']):.4f} ? {float(row[key+'_sd']):.4f}"
def preview(pages,name):
    target=ROOT.parent/'evidence'/'final_previews';target.mkdir(parents=True,exist_ok=True)
    thumbs=[]
    for i,image in enumerate(pages):
        thumb=image.copy();thumb.thumbnail((310,439));thumbs.append(thumb)
    contact=Image.new('RGB',(310*4,470*((len(thumbs)+3)//4)),'#dde5eb')
    for i,t in enumerate(thumbs):contact.paste(t,((i%4)*310,(i//4)*470))
    contact.save(target/(name+'_contact.png'))
    pages[0].save(target/(name+'_first.png'))
def build_report():
    audit=read_json('dataset_audit.json');test=read_csv('test_summary.csv');val=read_csv('validation_summary.csv');abl=read_csv('ablation.csv');archive=read_json('archive_audit.json')
    assert audit['provenance']['dataset']=='SANAD' and audit['sample_size']==4900
    scores={r['method']:r for r in test};valid={r['method']:r for r in val};cases=read_csv('error_case_studies.csv');pages=[]
    def new(title):
        p=Page(title,len(pages)+1,14);pages.append(p.image);return p
    p=new('Arabic News Classifier & Summarizer')
    p.h('Abstract')
    p.p('We implement a classical Arabic news assistant that classifies an article, extracts a short digest and retrieves related articles. The study uses 4,900 balanced articles from the Akhbarona portion of a locally supplied SANAD archive. After exact and lexical near-duplicate filtering, 3,430 articles train the models, 735 support validation, and 735 form a frozen test set. Headlines are held apart from the body field used as input.')
    p.p('Thirteen configurations compare counts, TF-IDF and manually trained skip-gram Word2Vec across three model seeds. The validation-selected TF-IDF SVM without stemming obtains test macro-F1 of '+pm(scores['tfidf_svm_no_stem'],'macro_f1')+'. BoW Naive Bayes has the highest observed test macro-F1, '+pm(scores['bow_nb'],'macro_f1')+', while averaged 100-dimensional Word2Vec reaches '+pm(scores['w2v100_svm'],'macro_f1')+'. The deployment choice remains fixed by validation.')
    p.p('TF-IDF retrieval achieves category-proxy Precision@5 of 0.8732. Scored summaries improve headline-overlap ROUGE-L from 0.1257 to 0.1348; the improvement remains smaller when headline copies in article bodies are excluded. These are proxy references, not gold summaries or human judgements. We inspect twelve of 53 genuine deployment-model errors and report limitations in labels, morphology and reference independence.')
    p.h('Team · AI407 · Fall 2026')
    p.table(['Student','ID'],MEMBERS,[850,240],size=20)
    p.p('Pharos University in Alexandria. Dataset/model results are measured locally. Exact publisher release and licence are not established by the archive metadata; human summary ratings, signatures and a real Colab service run remain outstanding. Coding-assistant support is disclosed; no student work history is invented.',size=21,color=MUTED)

    p=new('1 · Problem, hypotheses and coverage')
    p.p('The input is an Arabic news article. Outputs are one of seven corpus categories, an extractive digest, and related training articles. The intended use is efficient browsing: a category is a fallible prediction, not a statement about factual truth. All prediction runs locally without external AI APIs, chat models, Transformers or attention.')
    p.h('Hypotheses fixed before final test evaluation')
    p.p('H1: TF-IDF SVM outperforms averaged Word2Vec SVM in macro-F1. H2: normalization plus light stemming improves macro-F1 over otherwise equivalent cleaning without both operations. H3: scored summaries improve ROUGE-L over lead-3 against independent summary references. H1 and H2 use validation comparisons; H3 is not resolved by the headline proxy experiment.')
    p.h('Table 2 · Course topic coverage')
    p.table(['Topic','Notebook / component','Method'],[['Text Representation','02, 03 / experiment.py','Counts and TF-IDF'],['Word Embedding','02, 03 / embeddings.py','Manual SGNS Word2Vec'],['Text Classification','03, 04 / experiment.py','Majority, NB, linear SVM'],['Similarity Measures','03, 05 / algorithms.py','Manual cosine ranking'],['Question Answering','Not used','Outside assigned project'],['Summarization','03, 05 / algorithms.py','Lead-3; TF-IDF scoring']],[315,405,370],size=21)
    p.h('Research scope')
    p.p('This is a single-publisher, balanced-sample experiment. It does not claim a result on the entire SANAD collection, the original publisher split, another publisher, or a later time period. Macro-F1 is primary; accuracy is secondary. Per-class results, confusion matrices, ablations, three model seeds and concrete failures are retained in the results directory.')
    p.p('The supplied university project brief and team list were read in full. The system covers the five required topics for the assigned Arabic-news idea. Remaining human-only or external requirements are disclosed rather than represented by synthetic ratings or signatures.',size=22)

    p=new('2 · Dataset structure and provenance')
    p.h('Table 1 · Observed source collections')
    p.table(['Archive / publisher','Records','Empty bodies','Norm. duplicate excess'],[[r['archive'].replace('.zip','')+' / '+r['publisher'],str(r['records']),str(r['missing_body']),str(r['normalized_body_duplicate_excess'])] for r in archive['collections']],[520,170,170,230],size=19)
    p.p('Arabicdataset.zip contains four nested ZIPs. The full publisher files total 195,174 records; SANAD_SUBSET adds 110,900 overlapping records. The combined 306,074 file count is not a unique article count. No publisher collections or versions are silently merged. archive_audit.json preserves every class distribution and overlap statistic.',size=20)
    p.h('Actual fields and chosen population')
    p.p('Only SANAD_SUBSET.zip/akhbarona is used: 46,900 records, 6,700 each in Culture, Finance, Medical, Politics, Religion, Sports and Tech. The category is the parent directory. File contents contain explicit Title and Body markers; text features use Body. The supplied Train/Test folder name is preserved as provenance before fresh splitting. The chosen source has 61 empty bodies, one absent title and zero UTF-8 decode errors.',size=20)
    p.h('Version and licence evidence')
    p.p('The archive contains no licence, README, citation or release declaration. Windows Zone.Identifier identifies data.mendeley.com as the download host, but does not prove version 2 or any particular licence. The outer SHA-256 is e80a437e19db95fb455d6dee39602351fb953168fab09b9a2c65e75903364ef5. Exact inner hashes and local source evidence are saved in the audit. Raw news and large models are excluded from the submission ZIP.',size=20)

    p.h('Table 1 continued · Study dataset specification')
    p.table(['Field','Observed study value'],[['Dataset / language','SANAD / Arabic'],['Source / release','Local Mendeley-hosted archive; exact release unverified'],['Licence','No licence metadata in supplied archive; unverified'],['Fields','Body input; Title proxy reference; directory category'],['Classes','Culture, Finance, Medical, Politics, Religion, Sports, Tech'],['Roles / size','3,430 train / 735 validation / 735 test']],[280,810],size=16)

    p=new('3 · Split construction and preprocessing')
    p.h('Filtering before splitting')
    p.p('Canonical Arabic-body exact filtering covers all 46,900 Akhbarona subset records. It removes 462 redundant records in consistent-label groups, all 138 records in conflicting-label groups, and 25 additional short representatives, retaining 46,275 candidates. The raw normalized duplicate excess of 588 uses a different denominator/accounting: it includes conflicting and empty groups.')
    p.p('Seed 2026 selects 1,000 records per class. Exact word-trigram Jaccard >=0.85 with prefix filtering identifies lexical near duplicates; 6,995 of 7,000 survive. Then 700 per class are sampled. Stratified 70/15/15 splitting yields 490/105/105 per class, or 3,430/735/735 overall. Original partitions are pooled; these results are not comparable to the original benchmark split.')
    p.p('A second duplicate check on the final sample and ID/hash/cluster intersections find no matching duplicates across splits. Lexical thresholds do not exclude semantic paraphrases or separate reports about the same event. Vocabulary, IDF, scaling and embedding parameters are fit on training records only.')
    p.h('Arabic representation choices')
    p.p('Apply NFKC, HTML cleanup, URL/email removal, diacritic and tatweel removal. Arabic word features exclude numbers, Latin terms and punctuation. Optional normalization maps alef variants, alef maqsura and taa marbuta. A short inspectable stop list preserves negation. Light stemming strips at most one listed prefix and suffix with a minimum three-letter remainder.')
    p.p('These operations trade sparsity against lost distinctions, especially names. The winning validation configuration retains normalization and stopword removal but removes stemming. Original sentences remain available for extraction. Sentence boundaries use punctuation followed by whitespace and line breaks; missing punctuation and abbreviations remain weaknesses.')
    p.p('The Title field is never concatenated into inputs. However 113/735 original test bodies already repeat their normalized title. This source characteristic is explicitly audited in the summary evaluation, not concealed as independent reference overlap.',size=22)

    p=new('4 · Representations and word embeddings')
    p.h('Table 3 · Methods compared')
    p.table(['Method','Representation','Learning / baseline'],[['Majority class','None','Training-label mode'],['Multinomial NB','Sparse counts','Additive smoothing'],['Multinomial NB','Sparse TF-IDF','Alpha 0.1 / 1.0'],['Linear SVM','Sparse TF-IDF','Unigram/bigram settings'],['Linear SVM','Dense mean Word2Vec','Train-fitted scaling']],[320,350,420],size=22)
    p.p('Count vectors retain occurrence frequencies. TF-IDF uses sublinear term frequency, inverse document frequency and L2 normalization. min_df=2 and feature caps control memory. NB assumes conditional independence; TF-IDF is nonnegative but is not literally a count-event model. Linear SVM learns a separating decision function; its margins are not calibrated probabilities.')
    p.h('Manual skip-gram with negative sampling')
    p.p('The implementation maximizes log sigmoid(u·v_positive) plus log sigmoid(-u·v_negative) for five negatives per positive context. Negative draws follow training count^0.75; frequent tokens are subsampled. A dynamic window up to three, seeded initialization, clipped sigmoid and accumulated updates handle repeated indices without attention.')
    p.p('Both 50- and 100-dimensional embeddings train for three epochs with a 20,000-word vocabulary cap, min_count=3, batch size 256 and at most 200 tokens per article. The learning rate decreases from 0.025. Document vectors average all known tokens; all-OOV inputs give zero vectors. Scaling is training-only. The token cap is an explicit CPU-budget limitation.')
    p.h('Nearest-neighbour evidence')
    p.p('Actual neighbours for eight queries and three seeds are saved. For seed 13, the normalized economy query includes agriculture, tourism and commerce, while the sport query includes weakly related terms such as recovery and membership. Many cosine values are near 0.99. This suggests a shared directional component and limited semantic discrimination; the examples do not establish strong synonym representations.',size=22)

    p=new('5 · Retrieval, summaries and metrics')
    p.h('Manual cosine and retrieval')
    p.p('Cosine is (q·d)/(||q|| ||d||), with zero similarity for a zero norm. Stable ranking resolves ties. Each held-out article queries only training documents. Relevance means shared category, a coarse proxy. Precision@5 counts relevant results among five; Recall@5 divides by the 490 training documents in the query class. Hit@5 reports any relevant result; MRR uses the reciprocal rank of the first category match. A seeded random ranking is the baseline.')
    p.h('Manual extractive scoring and lead-3')
    p.p('Each sentence is transformed with training-fitted TF-IDF. Its weight mass divided by the square root of nonzero feature count is normalized within the article. Salience combines 0.9 of that score and a 0.1/(position+1) lead prior. Greedy selection subtracts 0.25 times maximum cosine similarity to selected sentences. Return up to three chosen sentences in source order. Lead-3 uses the same segmentation.')
    p.h('Evaluation protocol')
    p.p('Macro-F1 averages class F1 scores equally. Precision/recall and confusion matrices expose error asymmetry. Means and sample SD use three model seeds on the same split, not confidence across independently sampled corpora. Deterministic methods have zero SD up to rounding. No test-based retuning or train-plus-validation refit is performed.')
    p.p('Manual ROUGE-1/2 counts multiset n-gram overlap; ROUGE-L computes longest common subsequence with linear memory in reference length. Tokens use normalization without stemming or stopword removal. We compute per-article F-scores against publisher headlines and average them. Headline length and repeated copies affect this proxy; it is not equivalent to gold-summary ROUGE or human quality.')
    p.p('Thirty held-out articles and both outputs are exported outside the ZIP for real human relevance/coherence ratings and independent references. Zero human ratings were supplied. H3 remains unresolved under its original independent-reference formulation.',size=22)
    p=new('6 · Experimental setup and hyperparameters')
    p.h('Table 4 · Every configuration tried')
    specs=read_json('hyperparameters.json')
    settings=[]
    for s in specs:
        if s['representation']=='majority':detail='Training-label mode'
        elif s['representation']=='word2vec':detail=f"{s['dimensions']}d; window 3; 3 epochs; cap 200; C=1"
        else:
            detail=('alpha='+str(s['alpha']) if s['classifier']=='nb' else 'C='+str(s['C']))+f"; ngrams=1..{s['ngrams']}; vocab={s['features']}"
        cfg=s['preprocessing'];prep='full' if all(cfg.values()) else '/'.join(k+'=off' for k,v in cfg.items() if not v)
        settings.append([s['name'],detail,prep])
    p.table(['Run family','Main settings','Preprocessing'],settings,[390,470,230],size=17)
    p.p('Each row runs with seeds 13, 37 and 73: 39 validation runs. Select by mean validation macro-F1; freeze one winner per representation/classifier family and evaluate 15 selected-family seed runs on the test set. Deployment uses seed 13 by prior choice. The selected global method is tfidf_svm_no_stem.',size=22)
    p.p('Shared settings: min_df=2; SVM dual=False and max_iter=10,000; Word2Vec five negatives, min_count=3, max_vocab=20,000, batch size 256. NB count baseline uses alpha=1. The independent source/model hashes and exact configurations are retained. No claim is made about parameters outside this grid.',size=22)
    p.p('Local hardware: Python 3.12.10, 20 logical CPUs, 23.71 GiB RAM, RTX 4060 Laptop GPU (8,188 MiB). Models ran on CPU with four-thread limits during validation. GPU was not required. Package versions are recorded; fresh remote installation remains unverified.',size=21)

    p=new('7 · Classification results and model choice')
    p.h('Table 5 · Test results, mean ± sample SD')
    p.table(['Method','Macro-F1','Accuracy'],[[r['method'],pm(r,'macro_f1'),pm(r,'accuracy')] for r in test],[430,330,330],size=20)
    chart(p,RESULTS/'model_comparison.png',410)
    p.p('BoW NB has the highest observed test score, 0.9419 macro-F1. Its validation F1 was 0.9136, below the selected SVM at 0.9265. The ranking reversal demonstrates why choosing a deployment model from test results would reuse the evaluation set. We retain the validation-selected no-stemming TF-IDF SVM, whose test F1 is 0.9280.')
    p.p('Dense Word2Vec SVM reaches 0.9004 ± 0.0044, well above majority but below the selected sparse model. Mean embeddings lose word order and rare lexical indicators; limited corpus size, three epochs and the token cap also constrain learning. These are plausible explanations, not isolated causal findings.')
    p.p('The primary full-preprocessing TF-IDF and dense configurations share IDs and preprocessing. The selected SVM additionally benefits from a validation preprocessing study. Consequently the selected-model comparison combines representation and selected preprocessing; the full-preprocessing comparison in the ablation section better isolates representation.',size=21)

    p=new('8 · Per-class results and confusion')
    report=read_json('per_class_tfidf_svm_no_stem_13.json')
    p.table(['Class','Precision','Recall','F1','Support'],[[k,f(v['precision']),f(v['recall']),f(v['f1-score']),str(int(v['support']))] for k,v in report.items() if k in audit['raw_class_counts']],[300,205,205,205,175],size=20)
    chart(p,RESULTS/'confusion_matrix.png',590)
    p.p('The deployed seed-13 model makes 53 errors among 735 articles. Finance F1 is 0.8732 and Politics F1 0.8835, while Religion and Sports reach 0.9758. Medical recall is 0.9714 but precision is lower, consistent with some science, technology and market stories being assigned to Medical. Each class has 105 test examples; support imbalance does not explain these differences.',size=22)
    p.p('Saved outputs include every final prediction and per-class reports/confusion matrices for all 15 final runs. The selected-model confusion matrix is not substituted for the highest-scoring test model. Accuracy and macro recall coincide here because class supports are equal.',size=21)

    p=new('9 · Retrieval and summary evaluation')
    retr=read_csv('retrieval_summary.csv')
    p.table(['Retrieval','P@5','Recall@5','Hit@5','MRR'],[[r['method'],f(r['precision_at_5_mean']),f(r['recall_at_5_mean']),f(r['hit_at_5_mean']),f(r['mrr_mean'])] for r in retr],[290,200,200,200,200],size=21)
    p.p('TF-IDF P@5 is 0.8732 versus dense 0.8044 and random 0.1469. Recall@5 is numerically small because 490 training articles share each query label: its maximum is 5/490. The proxy rewards topical matching, not event-level relevance. All test queries search only the training index; random rankings vary across three seeds.',size=22)
    p.h('Headline-proxy ROUGE, all 735 articles')
    sr=read_csv('headline_rouge_summary.csv')
    p.table(['Summary method','ROUGE-1 F','ROUGE-2 F','ROUGE-L F'],[[r['method'],f(r['rouge1_f_mean']),f(r['rouge2_f_mean']),f(r['rougeL_f_mean'])] for r in sr],[370,240,240,240],size=22)
    p.p('Scored summaries improve ROUGE-L by 0.00910. A paired 2,000-resample bootstrap gives a 95% interval [0.00369, 0.01496] over articles. Scored outputs average 80.7 tokens versus lead 94.5, so shorter output may itself help F1 against very short headlines. This is not evidence of superior human readability.')
    p.h('Sensitivity to headlines copied inside bodies')
    sensitive=[r for r in read_csv('headline_overlap_sensitivity.csv') if r['subset']=='headline_not_verbatim_in_body']
    p.table(['Non-verbatim subset','Articles','ROUGE-L F'],[[r['method'],r['n_articles'],f(r['rougeL_f_mean'])] for r in sensitive],[490,230,370],size=22)
    p.p('The source body repeats the normalized headline in 113/735 cases, although our loader never appends Title to Body. The remaining 622 cases yield a smaller advantage (0.09376 vs 0.08879). Report both analyses. Independent reference summaries and the required human ratings remain unavailable; the proxy does not settle H3.',size=22)

    p=new('10 · Ablation and hypothesis verdicts')
    p.h('Table 6 · Validation ablations')
    p.table(['Changed component','Macro-F1','Delta vs full'],[[r['method'],f(r['validation_macro_f1']),f"{float(r['delta']):+.5f}"] for r in abl],[640,230,220],size=20)
    p.p('The full TF-IDF SVM has validation F1 0.92095. Removing stemming improves it by 0.00558. Removing both normalization and stemming improves it by 0.00141. Retaining stopwords changes F1 by -0.00007, too small to justify a strong general claim. Bigram features improve 0.00409 but also double the vocabulary cap, so this is not a clean one-factor ablation.')
    p.h('H1 · Sparse versus dense')
    p.p('Supported on validation: selected sparse 0.92653 vs selected dense 0.88244 (difference 0.04408). With full preprocessing held constant, TF-IDF SVM C=1 reaches 0.92095 and dense 100d reaches 0.88244, preserving the direction. The selected-model test difference is 0.02762, but test results did not trigger new tuning.')
    p.h('H2 · Normalization plus stemming')
    p.p('Not supported. Full preprocessing is 0.00141 below the no-normalization/no-stemming intervention. Comparing no-stemming with no-normalization/no-stemming suggests normalization alone is useful in this grid (+0.00416), while the stemming heuristic can erase discriminative surface forms. These interactions should be tested on additional splits before generalizing.')
    p.h('H3 · Independent-reference summarization')
    p.p('Unresolved in its original form because independent summaries and human ratings are absent. The narrower headline-overlap experiment favors the scored method on all articles and the non-verbatim subset. State this as a proxy observation, not a successful human-quality hypothesis test.')
    p.p('Three seeds quantify model randomness, not dataset uncertainty. Zero SD for deterministic sparse models is not certainty about generalization. No inferential claim about publisher/time transfer follows from this one balanced split.',size=22)

    for start,title in [(0,'11 · Error analysis: cases 1–6'),(6,'12 · Error analysis: cases 7–12')]:
        p=new(title)
        if start==0:
            p.p('Table 7 is a purposive twelve-case sample from 53 genuine test mistakes. Cases favor diverse true/predicted pairs and lower vocabulary coverage; category frequencies are not population estimates. Excerpts and exact SVM predicted-minus-true feature contributions are in error_case_studies.csv. These are assistant-reviewed interpretations, not human annotations or causal proof.',size=19)
        for r in cases[start:start+6]:
            p.h(f"{r['case']}. {r['true_label']} → {r['predicted_label']}")
            p.p(r['subject_english']+'. '+r['analysis'],size=19)
            p.p('ID '+r['id']+' · '+r['category'],size=15,color=MUTED)
        if start==6:
            counts=read_csv('error_category_counts.csv')
            p.h('Table 7 · Error types in the twelve-case sample')
            descriptions={
                'science_health_boundary':('Dinosaur study','Medical and science vocabulary'),
                'mixed_topics_entities':('Singer / football','Mixed topics and named entities'),
                'short_mixed_topic':('Exercise invention','Short text; overlapping cues'),
                'politics_economy_boundary':('Strike / food market','Economic, policy and health overlap'),
                'profile_event_imbalance':('Party announcement','Biography dominates event wording'),
                'editorial_label_boundary':('Satellite launch','Section differs from body topic')}
            p.table(['Type','Count','Example','Likely cause'],[[r['category'].replace('_',' '),r['count_in_12_case_sample'],*descriptions[r['category']]] for r in counts],[330,90,250,420],size=16,padding=12)
            p.p('Counts describe the purposive sample only. No test labels were changed.',size=15,color=MUTED)

    p=new('13 · Discussion, conclusion and references')
    p.h('Limits, ethics and future work')
    p.p('This single-source balanced sample does not measure full SANAD or cross-publisher transfer. Word-level deduplication misses paraphrases and shared events. Broad editorial labels blur topic boundaries. Normalization can harm names; averaged Word2Vec ignores order and has weak neighbours. Category relevance and headline ROUGE are imperfect proxies. Real human review, independent references and temporal/publisher holdouts are the highest-value next steps.',size=21)
    p.p('Source text can contain editorial bias, personal information and unverified claims. A classifier does not validate reporting. The interface preserves selected wording and exposes retrieved articles. Licence and release are not proved by local metadata; raw data and large models stay outside the ZIP. Students must supply real contribution hours/signatures and understand the full system. No ratings, signatures or missing evidence were invented.',size=21)
    p.h('Conclusion')
    p.p('The local system is trained, evaluated and functional. Sparse models outperform the bounded dense baseline; light stemming hurts the selected validation task. BoW NB has the best observed test F1, while the validation-selected SVM is deployed. Twelve real failure studies and summary-reference sensitivity analysis qualify the results. Human-only and external submission requirements remain explicitly unresolved.',size=21)
    p.h('References')
    refs=[
    '[1] Pharos University, AI407 (Fall 2026). NLP_Final_Project_2026 (1).pdf, 8 pp.; NLP Teams and Projects - All Sections (1).pdf, 6 pp. Supplied course requirements and assignment.',
    '[2] SANAD local source: Arabicdataset.zip, manually supplied 12 Dec 2026; Mendeley host recorded by Windows. Exact release/licence absent. Collection and SHA-256 evidence: archive_audit.json and dataset_audit.json.',
    '[3] Mikolov, T., Chen, K., Corrado, G., and Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. arXiv:1301.3781.',
    '[4] Mikolov, T. et al. (2013). Distributed Representations of Words and Phrases and their Compositionality. NeurIPS 26. arXiv:1310.4546.',
    '[5] Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out, pp. 74–81. ACL W04-1013.',
    '[6] Salton, G., and Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing & Management 24(5), 513–523.',
    '[7] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830. Library versions and links are included in the package.']
    for r in refs:p.p(r,size=18)
    save_pdf(ROOT/'report'/f'{TEAM}_Report.pdf',pages);preview(pages,'report');return len(pages)

def slide(title,kicker,bullets,index,total,image=None):
    im=Image.new('RGB',(1920,1080),NAVY);d=ImageDraw.Draw(im);d.rectangle((0,0,22,1080),fill=TEAL)
    d.text((100,65),kicker.upper(),font=font(25,True),fill='#79d8cf');y=145
    for line in wrap(title,font(58,True),1700):d.text((100,y),line,font=font(58,True),fill=WHITE);y+=78
    y+=35;width=950 if image else 1640
    for b in bullets:
        d.ellipse((105,y+13,116,y+24),fill='#79d8cf')
        for line in wrap(b,font(31),width):d.text((145,y),line,font=font(31),fill='#e3eaf2');y+=44
        y+=24
    if image:
        chartim=Image.open(image).convert('RGB');chartim.thumbnail((680,630));im.paste(chartim,(1180,300))
    if y>970:raise ValueError(f'Slide overflow {index}')
    d.line((100,990,1820,990),fill='#395769',width=2)
    d.text((100,1017),TEAM+' · AI407 · measured 4,900-article Akhbarona study',font=font(21),fill='#b1c3d0')
    d.text((1740,1017),f'{index:02d}/{total:02d}',font=font(21),fill='#b1c3d0');return im

def build_slides():
    rows=[
    ('Arabic News Classifier & Summarizer','Youssef · 0:00–0:30',['Arabic article → category, extractive digest and related reporting.','SANAD / Akhbarona: a measured 4,900-article study.','Classical NLP, manual Word2Vec, no external prediction APIs.']),
    ('What we tested','Youssef · 0:30–1:00',['H1: sparse TF-IDF beats averaged Word2Vec.','H2: normalization plus light stemming improves F1.','H3: scored summaries beat lead-3 against independent summaries.','The available headline reference is a narrower proxy for H3.']),
    ('One publisher, frozen split','Amr · 1:00–2:00',['46,900 Akhbarona source records, seven equally sized categories.','Filter exact/conflicting bodies; audit near duplicates in candidates.','Sample 700/class: 3,430 train, 735 validation, 735 test.','No exact or threshold-matching near duplicates in the final sample.']),
    ('Arabic preprocessing and representations','Amr · 2:00–3:00',['Normalize Arabic forms, remove diacritics/tatweel and markup.','Compare stopwords and conservative affix stripping.','Counts and TF-IDF; 50/100d Word2Vec, 3 epochs, 200-token cap.','Fit vocabulary, IDF, embeddings and scaling on training data only.']),
    ('Baselines and manual methods','Amr · 3:00–4:00',['Majority vs NB and linear SVM; sparse and dense inputs.','Manual cosine ranking; random retrieval baseline.','Lead-3 vs manual TF-IDF salience with redundancy penalty.','13 configurations × 3 seeds; one final test evaluation.']),
    ('Measured classification results','Mohamed · 4:00–5:00',['BoW NB: test macro-F1 0.9419.','TF-IDF NB: 0.9283; selected SVM: 0.9280.','Word2Vec SVM: 0.9004 ± 0.0044.','Majority: 0.0357.','Deploy validation-selected SVM; do not select from test scores.']),
    ('Where classification fails','Mohamed · 5:00–6:00',['53 errors in 735 deployment-model predictions.','Finance F1 0.8732; Politics 0.8835.','Religion and Sports F1 0.9758.','All predictions, per-class metrics and confusion matrices saved.']),
    ('Related articles and summaries','Mohamed · 6:00–7:00',['Retrieval P@5: TF-IDF 0.8732; Word2Vec 0.8044; random 0.1469.','Category matching is a relevance proxy, not event-level judgement.','Headline ROUGE-L: lead 0.1257; scored 0.1348.','Exclude 113 copied headlines: lead 0.0888; scored 0.0938.']),
    ('Ablation changes the conclusion','Ziad · 7:00–8:00',['Removing stemming raises validation F1 by 0.00558.','Removing normalization + stemming raises it by 0.00141.','H1 supported; H2 not supported on this split.','H3 unresolved without independent summaries and human ratings.']),
    ('Twelve concrete failure studies','Ziad · 8:00–9:00',['Dinosaur anatomy: Tech → Medical; shared scientific vocabulary.','Singer and World Cup: Culture → Sports; mixed topics.','Satellite launch: Finance → Tech; editorial section ambiguity.','Cases include IDs, excerpts and exact SVM feature contributions.']),
    ('Limits and conclusion','Ziad · 9:00–10:00',['Bounded same-publisher sample; no full-SANAD generalization claim.','Sparse models are strong; stemming is not automatically beneficial.','Headline proxy ROUGE is not human summary quality.','Licence/release evidence, human ratings and signatures remain pending.']),
    ('Live demo · three minutes','All members · 10:00–13:00',['0:00–0:30 paste an unseen Arabic article.','0:30–1:15 show category and explain uncertainty.','1:15–2:00 compare lead/scored summaries and sentence count.','2:00–3:00 open related articles, neighbours and measured results.'])]
    pages=[slide(t,k,b,i+1,len(rows),image=(RESULTS/'model_comparison.png' if i==5 else RESULTS/'confusion_matrix.png' if i==6 else None)) for i,(t,k,b) in enumerate(rows)]
    save_pdf(ROOT/'report'/f'{TEAM}_Slides.pdf',pages);preview(pages,'slides');return len(pages)

def build_logs():
    areas=[('Data and preprocessing','NB01; archive_audit.json; dataset_audit.json'),('Representations and embeddings','NB02; embeddings.py; nearest_neighbours.json'),('Models and evaluation','NB03; validation/test results and ablation'),('Errors, demo and presentation','NB04/05; error_case_studies.csv; app.py')]
    for (name,sid),(area,evidence) in zip(MEMBERS,areas):
        p=Page('Individual contribution log',1,1,'UNSIGNED · ACTUAL STUDENT RECORD REQUIRED')
        p.p(name,size=28);p.p('Student ID: '+sid)
        p.p('Weekly activity, personal hours and teammate signatures were not provided. This log does not claim that the student completed any listed task. Enter actual work and have one teammate co-sign. Coding-assistant implementation support must be disclosed as required by course policy.',size=23)
        p.h('Suggested review area, not an attestation')
        p.p(area);p.p(evidence,size=22)
        p.table(['Required field','Entry to be supplied by student'],[['Week / dates','________________________________'],['Task actually completed','________________________________'],['Hours actually worked','________________________________'],['Evidence: cell/run/report section','________________________________'],['Problems / resolution','________________________________'],['Student signature / date','________________________________'],['Teammate name / ID','________________________________'],['Teammate co-signature / date','________________________________']],[470,620],size=22)
        p.p('Add genuine weekly entries if more weeks were worked. Each member must understand the complete system for the individual viva.',size=22)
        save_pdf(ROOT/'contributions'/f'{TEAM}_{sid}_Log.pdf',[p.image])
def main():
    n=build_report();s=build_slides();build_logs();print(f'Built {n}-page measured report, {s}-slide deck, four unsigned logs')
if __name__=='__main__':main()

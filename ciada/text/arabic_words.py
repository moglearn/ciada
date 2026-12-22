"""Arabic read with all the ways its spelling leaves open, for the recording to choose from.

Arabic is written without its short vowels, without doubling and without most word endings. This module turns
a text into a `lattice.Lattice` of what may have been said:

- the commonest words from a table with their vowels, their usual endings optional (many speakers leave them out);
- any other word letter by letter, with a short vowel possible between two consonants, و and ي as a long vowel,
  a glide or the second half of ay / aw, and an ending possible after a last consonant;
- the article: its l becomes the "sun letter" after it, and its a is not said after a word that ends in a vowel.

How often a speaker says the endings is taken from the recording itself, in a first pass.
"""

from __future__ import annotations

import functools
import re
from typing import Sequence

import numpy as np

from .arabic import _ARABIC, is_vowel, read_arabic_script
from .lattice import Lattice

# word=ways, by commas. After a slash: a vowel that belongs at the end in careful speech and is often left out.
_TABLE = """
من=min,man في=fi على=ʕala إلى=ʔila عن=ʕan أن=ʔan,ʔanna إن=ʔinna,ʔin أو=ʔaw ما=ma لا=la قد=qad لقد=laqad مع=maʕ/a
لم=lam لن=lan هل=hal بل=bal ثم=θumm/a إذا=ʔiða إذ=ʔið إذن=ʔiðan لو=law كي=kaj لكي=likaj حتى=ħatta منذ=munð/u مذ=muð إلا=ʔilla ألا=ʔalla,ʔala أما=ʔamma إما=ʔimma
كما=kama بما=bima مما=mimma عما=ʕamma فيما=fima كلما=kullama ربما=rubbama بينما=bajnama عندما=ʕindama حينما=ħinama حيثما=ħajθuma أينما=ʔajnama مهما=mahma طالما=talama إنما=ʔinnama لما=lamma,lima
لأن=liʔann/a كأن=kaʔann/a بأن=biʔann/a لكن=lakin,lakinn/a سوف=sawf/a أم=ʔam,ʔumm نعم=naʕam كلا=kalla,kila بلى=bala يا=ja أيها=ʔajjuha أيتها=ʔajjatuha
هو=huw/a,hu هي=hij/a,hi هم=hum هن=hunn/a هما=huma أنا=ʔana نحن=naħn/u أنت=ʔant/a/i أنتم=ʔantum أنتن=ʔantunn/a أنتما=ʔantuma
هذا=haða هذه=haðih/i هؤلاء=haʔulaʔ/i ذلك=ðalik/a تلك=tilk/a أولئك=ʔulaʔik/a هكذا=hakaða كذلك=kaðalik/a لذلك=liðalik/a بذلك=biðalik/a لذا=liða ذا=ða ذو=ðu ذي=ði ذات=ðat/a/i/u هذان=haðan/i ذاك=ðak/a
الذي=allaði التي=allati الذين=allaðin/a اللذان=allaðan/i اللواتي=allawati اللاتي=allati اللي=illi,alli الي=ʔila,illi,ʔilajja
هنا=huna هناك=hunak/a هنالك=hunalik/a الآن=alʔan/a أين=ʔajn/a كيف=kajf/a متى=mata لماذا=limaða ماذا=maða كم=kam أي=ʔajj/u/i/a أية=ʔajja,ʔajjat/i/u كل=kull/u/i/a بعض=baʕd/u/i/a
ليس=lajs/a ليست=lajsat لست=last/u/a ليسوا=lajsu لسنا=lasna
كان=kan/a كانت=kanat كانوا=kanu كنت=kunt/u/a كنا=kunna يكون=jakun/u تكون=takun/u أكون=ʔakun/u نكون=nakun/u يكن=jakun تكن=takun أكن=ʔakun كن=kun سيكون=sajakun/u ستكون=satakun/u يكونوا=jakunu كونه=kawnuh/u كون=kawn
قال=qal/a قالت=qalat قالوا=qalu قلت=qult/u/a يقول=jaqul/u تقول=taqul/u أقول=ʔaqul/u نقول=naqul/u قل=qul يقولون=jaqulun/a قيل=qil/a
له=lah/u لها=laha لهم=lahum لك=lak/a/i لي=li لنا=lana لكم=lakum لهما=lahuma به=bih/i بها=biha بهم=bihim بك=bik/a بي=bi بنا=bina بكم=bikum
فيه=fih/i فيها=fiha فيهم=fihim فينا=fina فيك=fik/a منه=minh/u منها=minha منهم=minhum منك=mink/a مني=minni منا=minna منكم=minkum منهما=minhuma عنه=ʕanh/u عنها=ʕanha عنهم=ʕanhum عنك=ʕank/a عني=ʕanni عنا=ʕanna
عليه=ʕalajh/i عليها=ʕalajha عليهم=ʕalajhim عليك=ʕalajk/a/i علي=ʕalajja,ʕali علينا=ʕalajna عليكم=ʕalajkum إليه=ʔilajh/i إليها=ʔilajha إليهم=ʔilajhim إليك=ʔilajk/a إلي=ʔilajja,ʔilaj إلينا=ʔilajna إليكم=ʔilajkum
لديه=ladajh/i لديها=ladajha لديهم=ladajhim لديك=ladajk/a/i لدي=ladajja,ladaj لدينا=ladajna لديكم=ladajkum لدى=lada معه=maʕah/u معها=maʕaha معهم=maʕahum معك=maʕak/a/i معي=maʕi معنا=maʕana معكم=maʕakum
أنه=ʔannah/u أنها=ʔannaha أنهم=ʔannahum أنك=ʔannak/a/i أني=ʔanni أنني=ʔannani أننا=ʔannana أنكم=ʔannakum إنه=ʔinnah/u إنها=ʔinnaha إنهم=ʔinnahum إنك=ʔinnak/a/i إني=ʔinni إنني=ʔinnani إننا=ʔinnana
لأنه=liʔannah/u لأنها=liʔannaha لأنهم=liʔannahum لأنك=liʔannak/a لأني=liʔanni لأنني=liʔannani لأننا=liʔannana بأنه=biʔannah/u بأنها=biʔannaha بأنك=biʔannak/a بأني=biʔanni بأننا=biʔannana كأنه=kaʔannah/u كأنها=kaʔannaha لكنه=lakinnah/u لكنها=lakinnaha لكني=lakinni لكنني=lakinnani لكنهم=lakinnahum
كله=kulluh/u كلها=kulluha,kullaha كلهم=kulluhum كلنا=kulluna بعضها=baʕduha بعضهم=baʕduhum نفس=nafs/a/i/u نفسه=nafsih/i,nafsah/u,nafsuh/u نفسها=nafsaha,nafsiha نفسك=nafsak/a,nafsik/a نفسي=nafsi أنفسهم=ʔanfusihim,ʔanfusahum
قبل=qabl/a/i بعد=baʕd/a/u/i عند=ʕind/a بين=bajn/a تحت=taħt/a فوق=fawq/a أمام=ʔamam/a خلف=xalf/a وراء=waraʔ/a حول=ħawl/a خلال=xilal/a عبر=ʕabr/a ضد=didd/a نحو=naħw/a دون=dun/a بدون=bidun/i أثناء=ʔaθnaʔ/a داخل=daxil/a خارج=xaridʒ/a حيث=ħajθ/u غير=ɣajr/u/a/i مثل=miθl/a/u/i سوى=siwa ضمن=dimn/a حين=ħin/a حوالي=ħawalaj بجانب=bidʒanib/i بعدها=baʕdaha قبلها=qablaha بينهم=bajnahum بينهما=bajnahuma بيننا=bajnana عنده=ʕindah/u عندها=ʕindaha عندي=ʕindi عندك=ʕindak/a عندنا=ʕindana بعده=baʕdah/u قبله=qablah/u حوله=ħawlah/u حولها=ħawlaha
جدا=dʒiddan أيضا=ʔajdan أبدا=ʔabadan دائما=daʔiman كثيرا=kaθiran قليلا=qalilan غدا=ɣadan شكرا=ʃukran معا=maʕan أحيانا=ʔaħjanan فعلا=fiʕlan حقا=ħaqqan تماما=tamaman أولا=ʔawwalan تقريبا=taqriban طبعا=tabʕan مثلا=maθalan حاليا=ħalijjan غالبا=ɣaliban نظرا=naðaran بدلا=badalan سابقا=sabiqan لاحقا=laħiqan فورا=fawran سريعا=sariʕan جيدا=dʒajjidan قريبا=qariban مجددا=mudʒaddadan مرحبا=marħaban أهلا=ʔahlan عفوا=ʕafwan يوميا=jawmijjan خصوصا=xususan مباشرة=mubaʃaratan عادة=ʕadatan خاصة=xassatan,xassa فجأة=fadʒʔatan,fadʒʔa حسنا=ħasanan شيئا=ʃajʔan أحدا=ʔaħadan واحدا=waħidan يوما=jawman وحده=waħdah/u وحدها=waħdaha فقط=faqat أمس=ʔams/i اليوم=aljawm/a غير=ɣajr
يوم=jawm يومين=jawmajn/i أيام=ʔajjam ليلة=lajla ليل=lajl الليل=allajl الليلة=allajla ليلا=lajlan صيف=sajf صباح=sabaħ مساء=masaʔ أسبوع=ʔusbuʕ شهر=ʃahr سنة=sana سنوات=sanawat عام=ʕam ساعة=saʕa دقيقة=daqiqa وقت=waqt مرة=marra مرات=marrat مرتين=marratajn/i عدة=ʕiddat/i,ʕidda زمن=zaman
واحد=waħid واحدة=waħida أحد=ʔaħad إحدى=ʔiħda اثنان=iθnan/i اثنين=iθnajn/i اثنتين=iθnatajn/i ثلاثة=θalaθa ثلاث=θalaθ أربعة=ʔarbaʕa أربع=ʔarbaʕ خمسة=xamsa خمس=xams ستة=sitta ست=sitt سبعة=sabʕa سبع=sabʕ ثمانية=θamanija ثماني=θamani تسعة=tisʕa تسع=tisʕ عشرة=ʕaʃara عشر=ʕaʃar/a,ʕaʃr عشرين=ʕiʃrin/a عشرون=ʕiʃrun/a مئة=miʔa مائة=miʔa مئات=miʔat ألف=ʔalf آلاف=ʔalaf مليون=miljun
أول=ʔawwal الأول=alʔawwal الأولى=alʔula أولى=ʔula ثاني=θani ثانية=θanija ثالث=θaliθ أخيرا=ʔaxiran آخر=ʔaxar أخرى=ʔuxra الأخرى=alʔuxra الآخرين=alʔaxarin/a
أكثر=ʔakθar أقل=ʔaqall أكبر=ʔakbar أصغر=ʔasɣar أفضل=ʔafdal أحسن=ʔaħsan أجمل=ʔadʒmal أقوى=ʔaqwa أعلى=ʔaʕla أسرع=ʔasraʕ كبير=kabir كبيرة=kabira صغير=saɣir صغيرة=saɣira جديد=dʒadid جديدة=dʒadida قديم=qadim قديمة=qadima جيد=dʒajjid جيدة=dʒajjida جميل=dʒamil جميلة=dʒamila طويل=tawil طويلة=tawila كثير=kaθir كثيرة=kaθira قليل=qalil سعيد=saʕid صعب=saʕb سهل=sahl مهم=muhimm مهمة=muhimma,mahamma مختلف=muxtalif مختلفة=muxtalifa ممكن=mumkin خاص=xass حر=ħurr حق=ħaqq الحق=alħaqq صحيح=saħiħ معظم=muʕðam جميع=dʒamiʕ شديد=ʃadid قوي=qawijj أبيض=ʔabjad أسود=ʔaswad أحمر=ʔaħmar أخضر=ʔaxdar أزرق=ʔazraq
يمكن=jumkin/u يمكنك=jumkinuk/a يمكنه=jumkinuh/u يمكنني=jumkinuni يمكننا=jumkinuna يجب=jadʒib/u يريد=jurid/u تريد=turid/u أريد=ʔurid/u نريد=nurid/u أعرف=ʔaʕrif/u يعرف=jaʕrif/u تعرف=taʕrif/u أعتقد=ʔaʕtaqid/u يعتقد=jaʕtaqid/u أحب=ʔuħibb/u يحب=juħibb/u تحب=tuħibb/u نحب=nuħibb/u يستطيع=jastatiʕ/u أستطيع=ʔastatiʕ/u تستطيع=tastatiʕ/u نستطيع=nastatiʕ/u يعمل=jaʕmal/u تعمل=taʕmal/u أعمل=ʔaʕmal/u يذهب=jaðhab/u تذهب=taðhab/u أذهب=ʔaðhab/u نذهب=naðhab/u يأتي=jaʔti تأتي=taʔti يوجد=judʒad/u توجد=tudʒad/u يحدث=jaħduθ/u يعني=jaʕni يعيش=jaʕiʃ/u أعيش=ʔaʕiʃ/u يتم=jatimm/u تتم=tatimm/u ينبغي=janbaɣi يبدو=jabdu تبدو=tabdu يعد=juʕadd/u تعد=tuʕadd/u يعتبر=juʕtabar/u تعتبر=tuʕtabar/u يزال=jazal/u تزال=tazal/u يصبح=jusbiħ/u يقع=jaqaʕ/u تقع=taqaʕ/u يحتاج=jaħtadʒ/u أحتاج=ʔaħtadʒ/u يجعل=jadʒʕal/u يأكل=jaʔkul/u يشرب=jaʃrab/u يقرأ=jaqraʔ/u يكتب=jaktub/u يلعب=jalʕab/u ينام=janam/u يرى=jara أرى=ʔara ترى=tara يسمع=jasmaʕ/u أسمع=ʔasmaʕ/u يفهم=jafham/u أفهم=ʔafham/u أتمنى=ʔatamanna يتكلم=jatakallam/u أتكلم=ʔatakallam/u يتحدث=jataħaddaθ/u أفكر=ʔufakkir/u أظن=ʔaðunn/u
تم=tamm/a تمت=tammat ذهب=ðahab/a,ðahab ذهبت=ðahabt/u,ðahabat جاء=dʒaʔ/a جاءت=dʒaʔat صار=sar/a أصبح=ʔasbaħ/a أصبحت=ʔasbaħat,ʔasbaħt/u بدأ=badaʔ/a بدأت=badaʔat,badaʔt/u رأى=raʔa رأيت=raʔajt/u/a وجد=wadʒad/a وجدت=wadʒadt/u,wadʒadat أخذ=ʔaxað/a أخذت=ʔaxaðt/u,ʔaxaðat عرف=ʕaraf/a علم=ʕalim/a,ʕilm,ʕalam عمل=ʕamal,ʕamil/a فعل=faʕal/a,fiʕl فعلت=faʕalt/u/a,faʕalat وصل=wasal/a وصلت=wasalt/u,wasalat ترك=tarak/a كتب=katab/a,kutub/u خرج=xaradʒ/a دخل=daxal/a دخلت=daxalat,daxalt/u مات=mat/a عاد=ʕad/a نام=nam/a شاهد=ʃahad/a سمع=samiʕ/a سمعت=samiʕt/u فتح=fataħ/a أكل=ʔakal/a,ʔakl شرب=ʃarib/a لعب=laʕib/a جلس=dʒalas/a حدث=ħadaθ/a حصل=ħasal/a طلب=talab/a رجع=radʒaʕ/a ظل=ðall/a جعل=dʒaʕal/a أراد=ʔarad/a أردت=ʔaradt/u أعطى=ʔaʕta أحببت=ʔaħbabt/u نسيت=nasit/u قرأت=qaraʔt/u قرأ=qaraʔ/a قضى=qada خلق=xalaq/a آمن=ʔaman/a آمنوا=ʔamanu يؤمن=juʔmin/u قام=qam/a قامت=qamat
الله=allah/u/i/a والله=wallah/i لله=lillah/i بالله=billah/i اللهم=allahumm/a رب=rabb/i ربي=rabbi ربنا=rabbana ربك=rabbuk/a,rabbik/a النبي=annabijj/i رسول=rasul محمد=muħammad السلام=assalam صلى=salla سلم=sallam/a الدنيا=addunja الآخرة=alʔaxira الناس=annas/u/i/a الذكر=aððikr القرآن=alqurʔan
رجل=radʒul الرجل=arradʒul رجال=ridʒal امرأة=imraʔa المرأة=almarʔa نساء=nisaʔ ولد=walad بنت=bint طفل=tifl أطفال=ʔatfal الأطفال=alʔatfal أب=ʔab أبي=ʔabi أبو=ʔabu أبوك=ʔabuk/a أمي=ʔummi أخ=ʔax أخي=ʔaxi أختي=ʔuxti أخت=ʔuxt ابن=ibn ابنة=ibna ابني=ibni صديق=sadiq صديقي=sadiqi أصدقاء=ʔasdiqaʔ شخص=ʃaxs أشخاص=ʔaʃxas ناس=nas أهل=ʔahl زوج=zawdʒ زوجة=zawdʒa زوجتي=zawdʒati عائلة=ʕaʔila طبيب=tabib ملك=malik,mulk معلم=muʕallim مدير=mudir رئيس=raʔis السيد=assajjid سيد=sajjid سيدي=sajjidi
شيء=ʃajʔ الشيء=aʃʃajʔ أشياء=ʔaʃjaʔ بيت=bajt البيت=albajt منزل=manzil المنزل=almanzil غرفة=ɣurfa الغرفة=alɣurfa باب=bab الباب=albab مدينة=madina المدينة=almadina مدرسة=madrasa المدرسة=almadrasa العمل=alʕamal ماء=maʔ الماء=almaʔ طعام=taʕam الطعام=attaʕam كتاب=kitab الكتاب=alkitab سيارة=sajjara السيارة=assajjara طريق=tariq الطريق=attariq شارع=ʃariʕ أرض=ʔard الأرض=alʔard سماء=samaʔ السماء=assamaʔ شمس=ʃams الشمس=aʃʃams قمر=qamar القمر=alqamar بحر=baħr البحر=albaħr يد=jad يدي=jadi يده=jaduh/u,jadih/i عين=ʕajn عيني=ʕajni عينيه=ʕajnajh/i رأس=raʔs قلب=qalb القلب=alqalb قلبي=qalbi وجه=wadʒh صوت=sawt نار=nar النار=annar نفط=naft لون=lawn اسم=ism اسمي=ismi اسمه=ismuh/u اسمها=ismuha مال=mal المال=almal حياة=ħajat الحياة=alħajat حياتي=ħajati موت=mawt الموت=almawt حب=ħubb الحب=alħubb حرب=ħarb الحرب=alħarb سلام=salam خير=xajr الخير=alxajr شر=ʃarr نوم=nawm النوم=annawm جو=dʒaww قوة=quwwa عالم=ʕalam,ʕalim العالم=alʕalam دولة=dawla الدولة=addawla بلد=balad البلد=albalad بلاد=bilad البلاد=albilad لغة=luɣa اللغة=alluɣa كلمة=kalima كلام=kalam الكلام=alkalam سؤال=suʔal فكرة=fikra مشكلة=muʃkila مكان=makan المكان=almakan أماكن=ʔamakin جزء=dʒuzʔ نوع=nawʕ أنواع=ʔanwaʕ عدد=ʕadad حال=ħal أمر=ʔamr الأمر=alʔamr أمور=ʔumur سبب=sabab بسبب=bisabab/i بشكل=biʃakl/i شكل=ʃakl حول=ħawl كأس=kaʔs قهوة=qahwa شاي=ʃaj خبز=xubz لحم=laħm حليب=ħalib كلب=kalb قطة=qitta طائرة=taʔira هاتف=hatif الهاتف=alhatif مستشفى=mustaʃfa العربية=alʕarabijja عربي=ʕarabijj الإنترنت=alʔintarnit إنترنت=ʔintarnit
هيا=hajja تعال=taʕal/a انظر=unður/i اذهب=iðhab هات=hat دع=daʕ لعل=laʕall/a ليت=lajt/a بالفعل=bilfiʕl بالتأكيد=bittaʔkid بالطبع=bittabʕ بالنسبة=binnisbat/i للغاية=lilɣaja رغم=raɣm/a الرغم=arraɣm/i بالرغم=birraɣm/i
"""  # fmt: skip

_DIGRAPHS = ("dʒ",)
_MARKED = re.compile("[\u064b-\u0652\u0670]")
_ALIFS = str.maketrans("أإآٱ", "اااا")
_SUN = frozenset("تثدذرزسشصضطظلن")
_VOWEL_LETTERS = "اىوي"

# What a way costs, in natural-log units of the speech model's score
VOWEL = 1.0  # a short vowel between two consonants
CLUSTER = 3.0  # two consonants at the start of a word, or three in a row: Arabic does not have them
GLIDE = 2.0  # و or ي as ay, aw, or a glide where a long vowel is the usual reading
OWED = 1.0  # an ending that is written with its vowel mark, not said
ENDING = 4.0  # an ending on a word outside the table, or another one than the table has
LAST = 6.0  # an ending on the last word, where speakers stop on the consonant
RARER = 1.5  # each step down a table word's list of ways
HIATUS = 2.0  # the article's a after a word that ended in a vowel, and the article without it after a consonant
AS_WRITTEN = 2.0  # the article's l kept before a sun letter
UNSAID = 6.0  # the most a sound of the text may lose when nothing like it is heard
SPLIT = 2.0  # a table word said in another way than the table has, read by its letters
FULL = 0.5  # this many vowel marks for each letter: a text with all its vowels written, where none may come in

# What the speech model may hear for a sound, across speakers and accents
_ALIKE = {
    "a": "æɛɐɑʌəe", "i": "ɪeəɨy", "u": "ʊoɔʉɵ", "q": "kɡɢ", "k": "qɡ", "ʒ": "ɡɟʃ", "ð": "zdv", "z": "ðʒs", "θ": "stf", "d": "tðz", "t": "dθ",
    "ʔ": "ʕh", "ʕ": "ʔhħɑ", "ħ": "hxχ", "h": "ħ", "x": "χħh", "ɣ": "ʁɡr", "r": "ɾɹ", "b": "pv", "f": "v", "w": "vʋu", "j": "iʝ", "s": "zʃ", "l": "ɫ", "ʃ": "sʂ",
}  # fmt: skip


@functools.lru_cache(maxsize=4)
def _alike(units) -> dict[int, tuple[int, ...]]:
    out = {}
    for s, others in _ALIKE.items():
        own = units(s)
        out[own[0]] = tuple({u for o in others for u in units(o)} - {own[0]})
    return out


def _parse(way: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    stem, *ends = way.split("/")
    out, i = [], 0
    while i < len(stem):
        two = stem[i : i + 2]
        step = 2 if two in _DIGRAPHS else 1
        out.append(stem[i : i + step])
        i += step
    return tuple(out), tuple(ends)


@functools.lru_cache(maxsize=1)
def _tables() -> tuple[dict, dict]:
    exact: dict[str, list] = {}
    loose: dict[str, list] = {}
    for pair in _TABLE.split():
        word, ways = pair.split("=")
        for way in ways.split(","):
            p = _parse(way)
            if p not in exact.setdefault(word, []):
                exact[word].append(p)
    for word, ways in exact.items():  # hamza is often left off the alif
        for p in ways:
            key = word.translate(_ALIFS)
            if key != word and p not in loose.setdefault(key, []):
                loose[key].append(p)
    return exact, loose


_BEFORE = {"و": "wa", "ف": "fa", "ب": "bi", "ل": "li", "ك": "ka"}


def table_ways(word: str) -> list[tuple[tuple[str, ...], tuple[str, ...]]] | None:
    """The table's readings of a word without vowel marks: [(sounds, endings that belong)]. Also with و or ف ("and") in front."""
    exact, loose = _tables()
    for w in (word, word.replace("ى", "ي") if word.endswith("ى") else word):
        if w in exact:
            return exact[w]
    if word in loose:
        return loose[word]
    if len(word) > 2 and word[0] in "وف":
        rest = table_ways(word[1:]) if not (word[1] in "وف" and len(word) < 4) else None
        if rest:
            return [((*_BEFORE[word[0]], *(s[1:] if s[0] == "a" and word[1:3] == "ال" else s)), e) for s, e in rest]
    if len(word) > 4 and word[:2] == "ال" and word[2:] in exact:
        sun = word[2] in _SUN
        return [(("a", s[0] if sun else "l", *s), ()) for s, _ in exact[word[2:]]]
    return None


class _Word:
    """Builds one word into the lattice. States: (kind, consonants since the last vowel), kind "" at the start of the word."""

    def __init__(self, lattice: Lattice, tag: int, start: dict):
        self.g, self.tag = lattice, tag
        self.at = start  # state -> node; states are the number of consonants said since a vowel; -1: nothing said yet

    def step(self, ways: Sequence[tuple[Sequence[str], float]], free: bool = True) -> None:
        """Every way of the next letter, from every state. free: a short vowel may come in before a consonant."""
        g, new = self.g, {}

        def to(state):
            if state not in new:
                new[state] = []
            return new[state]

        for state, node in self.at.items():
            for sounds, cost in ways:
                if not sounds:
                    to(state).append((node, None, cost))
                    continue
                starts = [(node, state, cost)]
                if free and state > 0 and not is_vowel(sounds[0]):
                    v = g.node()
                    for s in "aiu":
                        g.arc(node, v, s, VOWEL, self.tag)
                    starts.append((v, 0, cost))
                for n0, s0, c0 in starts:
                    n, s = n0, s0
                    for k, x in enumerate(sounds):
                        s1 = 0 if is_vowel(x) else max(s, 0) + 1
                        c = c0 if k == 0 else 0.0
                        if free and s1 > 1 and k == 0 and (s1 > 2 or s0 == 1 and self.first):
                            c += CLUSTER
                        s1 = min(s1, 3)
                        if k == len(sounds) - 1:
                            to(s1).append((n, x, c))
                        else:
                            m = g.node()
                            g.arc(n, m, x, c, self.tag)
                            n = m
                        s = s1
        self.at = {}
        for state, arcs in new.items():
            b = g.node()
            for n, x, c in arcs:
                g.arc(n, b, x, c, self.tag)
            self.at[state] = b

    first = True  # still in the first consonants of the word


def _letters(word: str) -> tuple[list[list[tuple[tuple[str, ...], float]]], int]:
    """An unmarked word outside the table: for each letter its ways, and the place of the letter after the article (or -1),
    which follows it without a vowel."""
    out: list = []
    joined = -1
    w = word
    n = len(w)
    i = 0
    m = re.match("([وف]?[بك]?)ال(?=..)", w) or re.match("([وف]?ل)ل(?=...)", w)
    if m and n - m.end() >= 2:
        for c in m[1]:
            out.append([(tuple(_BEFORE[c]), 0.0)])
        nxt = w[m.end()]
        head = () if m[1] else ("a",)
        sound = _ARABIC.get(nxt, "")
        if nxt in _SUN and nxt != "ل":
            out.append([((*head, sound), 0.0), ((*head, "l"), AS_WRITTEN)])
        else:
            out.append([((*head, "l"), 0.0)])
        i = m.end()
        joined = len(out)
        if w[i] == "ا":
            out.append([(("i",), 0.0), (("a",), 1.0), (("u",), 1.0)])
            i += 1
    elif w[0] == "ا" and n > 2 and w[1] not in _VOWEL_LETTERS:
        out.append([(("i",), 0.0), (("a",), 0.5), (("u",), 1.0)])
        i = 1
    while i < n:
        c, before, after = w[i], w[i - 1] if i else "", w[i + 1] if i + 1 < n else ""
        if c in "أإ" and (i == 0 or i == joined or i == 1 and before in _BEFORE) and i + 1 < n and after not in _VOWEL_LETTERS:  # a hamza that opens a word has its vowel
            out.append([(("ʔ", "i"), 0.0)] if c == "إ" else [(("ʔ", "a"), 0.0), (("ʔ", "u"), 0.5)])
        elif c in "وي":
            glide, vowel, pair = ("w", "u", ("a", "w")) if c == "و" else ("j", "i", ("a", "j"))
            if i == 0 or before in "اىآ" and i or (before in "وي" and i):
                out.append([((glide,), 0.0)] + ([((vowel,), GLIDE)] if i else []))
            elif c == "و" and after == "ا" and i + 2 == n:  # the plural ending -u, written with a silent alif
                out.append([((vowel,), 0.0), (pair, GLIDE)])
                break
            elif after in ("ا", "ى", "ة") and after:
                out.append([(("a", glide), 0.0), ((glide,), 1.0), ((vowel, glide), 0.0 if c == "ي" else 1.0)])
            else:
                out.append([((vowel,), 0.0), (pair, GLIDE), ((glide,), CLUSTER)])
        elif c == "ة" and i == n - 1:
            out.append([(("a",), 0.0), (("a", "t"), ENDING)])
        elif c == "ه" and i == n - 1 and n > 2:
            out.append([(("h",), OWED), (("h", "u"), 0.0), (("h", "i"), 0.0)])
        elif c in "ىا" and i == n - 1:
            out.append([(("a",), 0.0)] + ([(("a", "n"), GLIDE)] if c == "ا" and n > 3 else []))
        else:
            out.append([(tuple(_ARABIC[c].split()), 0.0)])
        i += 1
    return out, joined


def _open(word: str) -> bool:
    return bool(word) and not _MARKED.search(word) and all(c in _ARABIC or c in "وي" for c in word)


def _split(word: str) -> tuple[str, str]:
    """A word whose vowel marks are all on its end, as the bare word and what the marks say there; other marked words come back whole."""
    m = re.fullmatch("([^\u064b-\u0652\u0670]+?)(?:([\u064e-\u0650\u064c\u064d])|\u064b\u0627?|\u0627\u064b)", word)
    if m:
        return m[1], _ENDS[m[2]] if m[2] else "an"
    return word, ""


_ENDS = {"\u064e": "a", "\u064f": "u", "\u0650": "i", "\u064c": "un", "\u064d": "in"}


def add_word(g: Lattice, word: str, sounds: Sequence[str], tag: int, before: dict, after: str | None = "", owing: float = 0.0) -> dict:
    """One word before the word `after` (None: it is the last), and after the nodes in `before` ({"V": after a vowel, "C": after a
    consonant or nothing}). -> the same for its end. word: "" if its sounds do not come from its letters."""
    ends: dict[str, list[tuple[int, str | None, float]]] = {"V": [], "C": []}
    stem, marked = _split(word)
    known = _open(stem)
    ways = table_ways(stem) if known else None
    joins = (after or "")[:2] == "ال"
    wasl = stem[:2] == "ال" or stem[:1] == "ا" and bool(ways) and is_vowel(ways[0][0][0]) or stem[:1] == "ا" and known and not ways

    def entry(with_a: bool) -> int:
        """A node from which the word starts with its opening a or i (with_a) or without it."""
        n = g.node()
        for kind, node in before.items():
            g.arc(node, n, None, HIATUS if (kind == "V") == with_a else 0.0, tag)
        return n

    def finish(node: int, last: str, owed: Sequence[str]) -> None:
        if marked and (stem[-1] == "ة" or not is_vowel(last)):
            v = g.node()
            if stem[-1] == "ة":  # its t is only said before an ending
                t = g.node()
                g.arc(node, t, "t", 0.0, tag)
                ends["V"].append((node, None, 0.0 if after is None else OWED))
                node, v = t, g.node()
            else:
                ends["C"].append((node, None, 0.0 if after is None else OWED))
            g.arc(node, v, marked[0], 0.0, tag)
            ends["V"].append((v, None, OWED if len(marked) > 1 else 0.0))
            if len(marked) > 1:
                ends["C"].append((v, "n", 0.0))
            return
        if is_vowel(last):
            ends["V"].append((node, None, 0.0))
            if len(marked) > 1:
                ends["C"].append((node, "n", 0.0))
            return
        if stem in ("من", "ومن"):  # its a is only said before the article
            owed = ("a",) if joins else ()
        if after is None:
            owed = ()
        ends["C"].append((node, None, owing if owed else 0.0))
        for v in "aiu":
            ends["V"].append((node, v, 0.0 if v in owed else LAST if after is None else ENDING))

    if ways:
        for k, (seq, owed) in enumerate(ways):
            drop = wasl and is_vowel(seq[0]) and len(seq) > 2
            for with_a in (True, False) if drop else (True,):
                first = entry(with_a) if drop else None
                node = g.node()
                for a in [first] if drop else before.values():
                    g.arc(a, node, None, RARER * k, tag)
                body = seq if with_a else seq[1:]
                for x in body:
                    m = g.node()
                    g.arc(node, m, x, 0.0, tag)
                    node = m
                finish(node, body[-1], owed)
    extra = SPLIT if ways else 0.0
    letters, joined = _letters(stem) if known else ([[((s,), 0.0)] for s in sounds], -1)
    full = not known and bool(word) and len(_MARKED.findall(word)) >= FULL * len(_MARKED.sub("", word))  # nothing left open
    doubled = {k for k in range(1, len(letters)) if not known and sounds[k] == sounds[k - 1]}
    openings = {with_a: entry(with_a) for with_a in (True, False)} if wasl else {}
    for with_a in (True, False) if wasl else (True,):
        start = g.node()
        for node in [openings[with_a]] if wasl else before.values():
            g.arc(node, start, None, extra, tag)
        w = _Word(g, tag, {-1: start})
        ls = letters if with_a else [[(s[1:], c) for s, c in letters[0]]] + letters[1:]
        for j, ways_ in enumerate(ls):
            w.step(ways_, j != joined and j not in doubled and not full)
            if all(s == 0 or s > 1 for s in w.at):
                w.first = False
        for state, node in w.at.items():
            if not known:
                ends["C" if state else "V"].append((node, None, 0.0))
            else:
                finish(node, "t" if state else "a", ())
    out = {}
    for kind, arcs in ends.items():
        if arcs:
            b = g.node()
            for n, v, c in arcs:
                g.arc(n, b, v, c, tag)
            out[kind] = b
    return out


def by_ear(words: Sequence[str], sounds: Sequence[Sequence[str]], log_probs: np.ndarray, units) -> list[list[str]]:
    """The sounds of every word as the recording has them.

    sounds: the letters-only reading of each word. A word whose sounds are not that reading (a number, a name in
    Latin letters) is taken as it is.
    """
    own = [read_arabic_script(w) == list(s) for w, s in zip(words, sounds)]
    texts = [w if ok else "" for w, ok in zip(words, own)]
    # words that show whether this speaker says the endings: not before the article, whose a sounds the same
    owes = [k for k, w in enumerate(texts) if _open(w) and texts[k + 1 : k + 2] and texts[k + 1][:2] != "ال" and any(e for _, e in table_ways(w) or ()) and w not in ("من", "ومن")]
    owing, out = 0.0, None  # what a table word costs without the ending it has in careful speech
    for again in (True, False) if owes else (False,):
        out = _one_pass(texts, sounds, log_probs, units, owing)
        if out is None:
            return [list(s) for s in sounds]
        if again:  # some speakers say the endings and some do not
            said = sum(is_vowel(out[k][-1]) for k in owes)
            owing = float(np.log((said + 1) / (len(owes) - said + 1)))
    return out


def _one_pass(words, sounds, log_probs, units, owing: float) -> list[list[str]] | None:
    g = Lattice()
    at = {"C": 0}
    for k, (word, s) in enumerate(zip(words, sounds)):
        at = add_word(g, word, s, k, at, words[k + 1] if k + 1 < len(words) else None, owing)
    last = g.node()
    for node in at.values():
        g.arc(node, last, None)
    best = g.best(log_probs, units, last, _alike(units), UNSAID)
    if best is None:
        return None
    out: list[list[str]] = [[] for _ in words]
    for s, k in best:
        out[k].append(s)
    for word, o in zip(words, out):  # the opening vowel stays in the reading where it melts into the one before it
        if o and word[:1] == "ا" and not is_vowel(o[0]) and o[0] != "ʔ":
            o.insert(0, "a" if word[1:2] == "ل" else "i")
    return [o or list(s) for o, s in zip(out, sounds)]

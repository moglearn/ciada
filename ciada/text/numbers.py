"""Numbers, prices, dates, times, units, symbols and short forms, as words.

`readings(words, language)` finds the tokens a letter-by-letter reader cannot handle ("$2.5", "1990s",
"km/h", "H5N1", "XVI") and says every way each is commonly read. Nothing here decides which one was
said: "2026" comes back as "twenty twenty-six", "two thousand twenty-six" and so on, likeliest
first, and the recording picks (`choose.settle`).

A token is read in parts, each with its own list of ways: "2-3" is ["two"], ["to", "", "dash"],
["three"]. Every part belongs to one token of the text, in the order spoken, so "$5 million" puts
"dollars" on the second token and every token still gets a time of its own.

How a language counts is a short table: `base text` entries, the largest base that fits the
number being used, or `=number text` for one number that does not follow. In the text, < is how
many times the base's power of ten goes in, > what is left over; `exact, with something left over`
when the two differ; (a|b) are choices. What a language says around numbers is in `SAY`. To add a
language, write those two entries.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from typing import Sequence

MOST = 64  # readings kept per token


COUNT = {
    "en": "0 (zero|oh|nought);1 one;2 two;3 three;4 four;5 five;6 six;7 seven;8 eight;9 nine;10 ten;11 eleven;12 twelve;13 thirteen;14 fourteen;"
    "15 fifteen;16 sixteen;17 seventeen;18 eighteen;19 nineteen;20 twenty;30 thirty;40 forty;50 fifty;60 sixty;70 seventy;80 eighty;90 ninety;"
    "100 (one|a) hundred, (one|a) hundred (and|) >;200 < hundred, < hundred (and|) >;1000 (one|a) thousand, (one|a) thousand (|and) >;2000 < thousand, < thousand (|and) >;"
    "1000000 (one|a) million, (one|a) million >;2000000 < million;1000000000 < billion;1000000000000 < trillion",
    "es": "0 cero;1 (uno|un|una);2 dos;3 tres;4 cuatro;5 cinco;6 seis;7 siete;8 ocho;9 nueve;10 diez;11 once;12 doce;13 trece;14 catorce;15 quince;"
    "16 dieciséis;17 diecisiete;18 dieciocho;19 diecinueve;20 veinte;=21 (veintiuno|veintiún|veintiuna);=22 veintidós;=23 veintitrés;=24 veinticuatro;=25 veinticinco;"
    "=26 veintiséis;=27 veintisiete;=28 veintiocho;=29 veintinueve;30 treinta, treinta y >;40 cuarenta, cuarenta y >;50 cincuenta, cincuenta y >;60 sesenta, sesenta y >;"
    "70 setenta, setenta y >;80 ochenta, ochenta y >;90 noventa, noventa y >;100 cien, ciento >;200 (doscientos|doscientas);300 (trescientos|trescientas);"
    "400 (cuatrocientos|cuatrocientas);500 (quinientos|quinientas);600 (seiscientos|seiscientas);700 (setecientos|setecientas);800 (ochocientos|ochocientas);"
    "900 (novecientos|novecientas);1000 mil;2000 < mil;1000000 un millón;2000000 < millones",
    "fr": "0 zéro;1 (un|une);2 (deux|deuz);3 trois;4 quatre;5 (cinq|cin);6 (six|si|siz);7 sept;8 (huit|hui);9 (neuf|neuve);10 (dix|di|diz);11 onze;12 douze;13 treize;14 quatorze;15 quinze;16 seize;"
    "=17 (dis sept|dix sept);=18 diz huit;=19 diz neuf;20 (vingt|vinte), vinte >;=21 vingt /t.e/ (un|une);30 trente;=31 trente et (un|une);40 quarante;=41 quarante et (un|une);50 cinquante;"
    "=51 cinquante et (un|une);60 soixante;=61 soixante et (un|une);=71 soixante et onze;80 (quatre vingt|quatre vinz), quatre vingt >;"
    "100 (cent|cente), (cent|cente) >;200 < (cent|cente), < (cent|cente) >;1000 mille;2000 < mille;1000000 < million;2000000 < millions;1000000000 < milliard;2000000000 < milliards",
    "de": "0 null;1 (eins|ein|eine|einen|einem|einer);2 (zwei|zwo);3 drei;4 vier;5 fünf;6 sechs;7 sieben;8 acht;9 neun;10 zehn;11 elf;12 zwölf;13 dreizehn;14 vierzehn;15 fünfzehn;16 sechzehn;17 siebzehn;"
    "18 achtzehn;19 neunzehn;20 zwanzig, > und zwanzig;30 dreißig, > und dreißig;40 vierzig, > und vierzig;50 fünfzig, > und fünfzig;60 sechzig, > und sechzig;70 siebzig, > und siebzig;"
    "80 achtzig, > und achtzig;90 neunzig, > und neunzig;100 (hundert|einhundert), (hundert|einhundert) (|und) >;200 < hundert;1000 (tausend|eintausend);2000 < tausend;1000000 eine million;"
    "2000000 < millionen;1000000000 eine milliarde;2000000000 < milliarden",
    "it": "0 zero;1 (uno|un|una);2 due;3 tre;4 quattro;5 cinque;6 sei;7 sette;8 otto;9 nove;10 dieci;11 undici;12 dodici;13 tredici;14 quattordici;15 quindici;16 sedici;17 diciassette;18 diciotto;19 diciannove;"
    "20 venti;30 trenta;40 quaranta;50 cinquanta;60 sessanta;70 settanta;80 ottanta;90 novanta;100 cento;200 < cento;1000 mille;2000 < mila;1000000 un milione;2000000 < milioni;1000000000 un miliardo;2000000000 < miliardi",
    "pt": "0 zero;1 (um|uma);2 (dois|duas);3 três;4 quatro;5 cinco;6 (seis|meia);7 sete;8 oito;9 nove;10 dez;11 onze;12 doze;13 treze;14 (quatorze|catorze);15 quinze;16 (dezesseis|dezasseis);17 (dezessete|dezassete);18 dezoito;"
    "19 (dezenove|dezanove);20 vinte, vinte e >;30 trinta, trinta e >;40 quarenta, quarenta e >;50 cinquenta, cinquenta e >;60 sessenta, sessenta e >;70 setenta, setenta e >;80 oitenta, oitenta e >;90 noventa, noventa e >;"
    "100 cem, cento e >;200 (duzentos|duzentas), (duzentos|duzentas) e >;300 (trezentos|trezentas), (trezentos|trezentas) e >;400 (quatrocentos|quatrocentas), (quatrocentos|quatrocentas) e >;"
    "500 (quinhentos|quinhentas), (quinhentos|quinhentas) e >;600 (seiscentos|seiscentas), (seiscentos|seiscentas) e >;700 (setecentos|setecentas), (setecentos|setecentas) e >;"
    "800 (oitocentos|oitocentas), (oitocentos|oitocentas) e >;900 (novecentos|novecentas), (novecentos|novecentas) e >;1000 mil, mil (e|) >;2000 < mil, < mil (e|) >;1000000 um milhão;2000000 < milhões;1000000000 um bilhão;2000000000 < bilhões",
    "ru": "0 (ноль|нуль);1 (один|одна|одно|одного|одной);2 (два|две|двух);3 (три|трёх);4 (четыре|четырёх);5 (пять|пяти);6 (шесть|шести);7 (семь|семи);8 (восемь|восьми);9 (девять|девяти);10 (десять|десяти);"
    "11 (одиннадцать|одиннадцати);12 (двенадцать|двенадцати);13 (тринадцать|тринадцати);14 (четырнадцать|четырнадцати);15 (пятнадцать|пятнадцати);16 (шестнадцать|шестнадцати);17 (семнадцать|семнадцати);"
    "18 (восемнадцать|восемнадцати);19 (девятнадцать|девятнадцати);20 (двадцать|двадцати);30 (тридцать|тридцати);40 (сорок|сорока);50 (пятьдесят|пятидесяти);60 (шестьдесят|шестидесяти);70 (семьдесят|семидесяти);"
    "80 (восемьдесят|восьмидесяти);90 (девяносто|девяноста);100 (сто|ста);200 (двести|двухсот);300 (триста|трёхсот);400 (четыреста|четырёхсот);500 (пятьсот|пятисот);600 (шестьсот|шестисот);700 (семьсот|семисот);"
    "800 (восемьсот|восьмисот);900 (девятьсот|девятисот);1000 (тысяча|одна тысяча|тысячи|тысяч);2000 < (тысяч|тысячи);1000000 (миллион|один миллион|миллиона);2000000 < (миллионов|миллиона);1000000000 (миллиард|миллиарда);2000000000 < (миллиардов|миллиарда)",
    "zh": "0 (零|〇);1 一;2 二;3 三;4 四;5 五;6 六;7 七;8 八;9 九;10 十;20 <十;100 <百;200 (二|两)百;300 <百;1000 <千;2000 (二|两)千;3000 <千;10000 <万;20000 (二|两)万;30000 <万;100000000 <亿",
    "ko": "0 (영|공);1 일;2 이;3 삼;4 사;5 오;6 육;7 칠;8 팔;9 구;10 십;=16 (심뉵|십육);20 <십;100 백;200 <백;1000 천;2000 <천;10000 만;20000 <만;100000000 <억",
    "nl": "0 nul;1 (een|één);2 twee;3 drie;4 vier;5 vijf;6 zes;7 zeven;8 acht;9 negen;10 tien;11 elf;12 twaalf;13 dertien;14 veertien;15 vijftien;16 zestien;17 zeventien;18 achttien;19 negentien;"
    "20 twintig, > en twintig;30 dertig, > en dertig;40 veertig, > en veertig;50 vijftig, > en vijftig;60 zestig, > en zestig;70 zeventig, > en zeventig;80 tachtig, > en tachtig;90 negentig, > en negentig;"
    "100 honderd;200 < honderd;1000 duizend;2000 < duizend;1000000 < miljoen;1000000000 < miljard",
    "sv": "0 noll;1 (ett|en);2 två;3 tre;4 fyra;5 fem;6 sex;7 sju;8 åtta;9 nio;10 tio;11 elva;12 tolv;13 tretton;14 fjorton;15 femton;16 sexton;17 sjutton;18 arton;19 nitton;20 (tjugo|tjugi);30 (trettio|tretti);40 (förtio|förti);"
    "50 (femtio|femti);60 (sextio|sexti);70 (sjuttio|sjutti);80 (åttio|åtti);90 (nittio|nitti);100 (hundra|ett hundra);200 < hundra;1000 (tusen|ett tusen);2000 < tusen;1000000 en miljon;2000000 < miljoner;1000000000 en miljard;2000000000 < miljarder",
    "tr": "0 sıfır;1 bir;2 iki;3 üç;4 dört;5 beş;6 altı;7 yedi;8 sekiz;9 dokuz;10 on;20 yirmi;30 otuz;40 kırk;50 elli;60 altmış;70 yetmiş;80 seksen;90 doksan;100 yüz;200 < yüz;1000 bin;2000 < bin;1000000 < milyon;1000000000 < milyar",
    "vi": "0 không;1 một;2 hai;3 ba;4 bốn;5 năm;6 sáu;7 bảy;8 tám;9 chín;10 mười;=15 mười lăm;20 < mươi;100 < trăm;1000 < (nghìn|ngàn);1000000 < triệu;1000000000 < tỷ",
    "id": "0 (nol|kosong);1 satu;2 dua;3 tiga;4 empat;5 lima;6 enam;7 tujuh;8 delapan;9 sembilan;10 sepuluh;11 sebelas;12 dua belas;13 tiga belas;14 empat belas;15 lima belas;16 enam belas;17 tujuh belas;18 delapan belas;19 sembilan belas;"
    "20 < puluh;100 seratus;200 < ratus;1000 seribu;2000 < ribu;1000000 < juta;1000000000 < miliar",
    "sw": "0 sifuri;1 (moja|mmoja);2 (mbili|wawili);3 (tatu|watatu);4 (nne|wanne);5 (tano|watano);6 sita;7 saba;8 (nane|wanane);9 tisa;10 kumi, kumi na >;20 ishirini, ishirini na >;30 thelathini, thelathini na >;40 arobaini, arobaini na >;"
    "50 hamsini, hamsini na >;60 sitini, sitini na >;70 sabini, sabini na >;80 themanini, themanini na >;90 tisini, tisini na >;100 mia (moja|), mia (moja|) (na|) >;200 mia <, mia < (na|) >;1000 elfu (moja|), elfu (moja|) (na|) >;2000 elfu <, elfu < (na|) >;1000000 milioni <",
    "cs": "0 nula;1 (jedna|jeden|jedno);2 (dva|dvě|dvou);3 (tři|tří);4 (čtyři|čtyř);5 (pět|pěti);6 (šest|šesti);7 (sedm|sedmi);8 (osm|osmi);9 (devět|devíti);10 (deset|deseti);11 (jedenáct|jedenácti);12 (dvanáct|dvanácti);13 (třináct|třinácti);"
    "14 (čtrnáct|čtrnácti);15 (patnáct|patnácti);16 (šestnáct|šestnácti);17 (sedmnáct|sedmnácti);18 (osmnáct|osmnácti);19 (devatenáct|devatenácti);20 (dvacet|dvaceti);30 (třicet|třiceti);40 (čtyřicet|čtyřiceti);50 (padesát|padesáti);"
    "60 (šedesát|šedesáti);70 (sedmdesát|sedmdesáti);80 (osmdesát|osmdesáti);90 (devadesát|devadesáti);100 (sto|sta);200 (dvě stě|dvou set);300 < (sta|set);500 < set;1000 (tisíc|tisíce);2000 < (tisíc|tisíce);1000000 (milion|jeden milion);2000000 < (milionů|miliony);1000000000 (miliarda|jedna miliarda);2000000000 < (miliard|miliardy)",
    "yue": "0 零;1 一;2 二;3 三;4 四;5 五;6 六;7 七;8 八;9 九;10 十;20 <十;100 <百;200 (二|兩)百;300 <百;1000 <千;2000 (二|兩)千;3000 <千;10000 <萬;20000 (二|兩)萬;30000 <萬;100000000 <億",
    "th": "0 ศูนย์;1 หนึ่ง;2 สอง;3 สาม;4 สี่;5 ห้า;6 หก;7 เจ็ด;8 แปด;9 เก้า;10 สิบ;20 ยี่ สิบ;30 < สิบ;100 (หนึ่ง|) ร้อย;200 < ร้อย;1000 (หนึ่ง|) พัน;2000 < พัน;10000 (หนึ่ง|) หมื่น;20000 < หมื่น;100000 (หนึ่ง|) แสน;200000 < แสน;1000000 < ล้าน",
    "el": "0 μηδέν;1 (ένα|ένας|μία|μια);2 δύο;3 (τρία|τρεις|τριών);4 (τέσσερα|τέσσερις|τεσσάρων);5 πέντε;6 έξι;7 (επτά|εφτά);8 (οκτώ|οχτώ);9 (εννέα|εννιά);10 δέκα;11 έντεκα;12 δώδεκα;13 (δεκατρία|δεκατρείς);14 (δεκατέσσερα|δεκατέσσερις);"
    "15 δεκαπέντε;16 (δεκαέξι|δεκάξι);17 (δεκαεπτά|δεκαεφτά);18 (δεκαοκτώ|δεκαοχτώ);19 (δεκαεννέα|δεκαεννιά);20 είκοσι;30 τριάντα;40 σαράντα;50 πενήντα;60 εξήντα;70 εβδομήντα;80 ογδόντα;90 ενενήντα;100 εκατό, εκατόν >;200 (διακόσια|διακόσιες|διακόσιοι);"
    "300 (τριακόσια|τριακόσιες|τριακόσιοι);400 (τετρακόσια|τετρακόσιες|τετρακόσιοι);500 (πεντακόσια|πεντακόσιες|πεντακόσιοι);600 (εξακόσια|εξακόσιες|εξακόσιοι);700 (επτακόσια|εφτακόσια|επτακόσιες);800 (οκτακόσια|οχτακόσια|οκτακόσιες);"
    "900 (εννιακόσια|εννεακόσια|εννιακόσιες);1000 (χίλια|χίλιες|χίλιοι);2000 < χιλιάδες;1000000 ένα εκατομμύριο;2000000 < εκατομμύρια;1000000000 ένα δισεκατομμύριο;2000000000 < δισεκατομμύρια",
    "pl": "0 zero;1 (jeden|jedna|jedno);2 (dwa|dwie|dwóch);3 (trzy|trzech);4 (cztery|czterech);5 (pięć|pięciu);6 (sześć|sześciu);7 (siedem|siedmiu);8 (osiem|ośmiu);9 (dziewięć|dziewięciu);10 (dziesięć|dziesięciu);11 (jedenaście|jedenastu);12 (dwanaście|dwunastu);"
    "13 (trzynaście|trzynastu);14 (czternaście|czternastu);15 (piętnaście|piętnastu);16 (szesnaście|szesnastu);17 (siedemnaście|siedemnastu);18 (osiemnaście|osiemnastu);19 (dziewiętnaście|dziewiętnastu);20 (dwadzieścia|dwudziestu);30 (trzydzieści|trzydziestu);"
    "40 (czterdzieści|czterdziestu);50 (pięćdziesiąt|pięćdziesięciu);60 (sześćdziesiąt|sześćdziesięciu);70 (siedemdziesiąt|siedemdziesięciu);80 (osiemdziesiąt|osiemdziesięciu);90 (dziewięćdziesiąt|dziewięćdziesięciu);100 (sto|stu);200 (dwieście|dwustu);"
    "300 (trzysta|trzystu);400 (czterysta|czterystu);500 pięćset;600 sześćset;700 siedemset;800 osiemset;900 dziewięćset;1000 (tysiąc|tysiąca);2000 < (tysiące|tysięcy);5000 < tysięcy;1000000 milion;2000000 < (miliony|milionów);5000000 < milionów;1000000000 miliard;2000000000 < (miliardy|miliardów);5000000000 < miliardów",
    "uk": "0 нуль;1 (один|одна|одне);2 (два|дві|двох);3 (три|трьох);4 (чотири|чотирьох);5 (п'ять|п'яти);6 (шість|шести);7 (сім|семи);8 (вісім|восьми);9 (дев'ять|дев'яти);10 (десять|десяти);11 одинадцять;12 дванадцять;13 тринадцять;14 чотирнадцять;15 п'ятнадцять;"
    "16 шістнадцять;17 сімнадцять;18 вісімнадцять;19 дев'ятнадцять;20 двадцять;30 тридцять;40 сорок;50 п'ятдесят;60 шістдесят;70 сімдесят;80 вісімдесят;90 дев'яносто;100 (сто|ста);200 двісті;300 триста;400 чотириста;500 п'ятсот;600 шістсот;700 сімсот;800 вісімсот;"
    "900 дев'ятсот;1000 (тисяча|одна тисяча|тисячі);2000 < (тисячі|тисяч);5000 < (тисяч|тисячі);1000000 (мільйон|один мільйон);2000000 < (мільйони|мільйонів);1000000000 (мільярд|один мільярд);2000000000 < (мільярди|мільярдів)",
    "ca": "0 zero;1 (un|una|u);2 (dos|dues);3 tres;4 quatre;5 cinc;6 sis;7 set;8 (vuit|huit);9 nou;10 deu;11 onze;12 dotze;13 tretze;14 catorze;15 quinze;16 setze;17 (disset|desset);18 (divuit|dihuit);19 (dinou|denou);20 vint, vint i >;30 trenta;40 quaranta;50 cinquanta;"
    "60 seixanta;70 setanta;80 (vuitanta|huitanta);90 noranta;100 cent;200 (dos cents|dues centes);300 < (cents|centes);1000 mil;2000 < mil;1000000 un milió;2000000 < milions",
    "gl": "0 cero;1 (un|unha);2 (dous|dúas);3 tres;4 catro;5 cinco;6 seis;7 sete;8 oito;9 nove;10 dez;11 once;12 doce;13 trece;14 catorce;15 quince;16 dezaseis;17 dezasete;18 dezaoito;19 dezanove;20 vinte, vinte e >;30 trinta, trinta e >;40 corenta, corenta e >;"
    "50 cincuenta, cincuenta e >;60 sesenta, sesenta e >;70 setenta, setenta e >;80 oitenta, oitenta e >;90 noventa, noventa e >;100 cen, cento >;200 (douscentos|duascentas);300 (trescentos|trescentas);400 (catrocentos|catrocentas);500 (cincocentos|quiñentos|cincocentas);"
    "600 (seiscentos|seiscentas);700 (setecentos|setecentas);800 (oitocentos|oitocentas);900 (novecentos|novecentas);1000 mil;2000 < mil;1000000 un millón;2000000 < millóns",
    "ro": "0 zero;1 (unu|una|un|o);2 (doi|două);3 trei;4 patru;5 cinci;6 șase;7 șapte;8 opt;9 nouă;10 zece;11 unsprezece;12 (doisprezece|douăsprezece);13 treisprezece;14 paisprezece;15 cincisprezece;16 șaisprezece;17 șaptesprezece;18 optsprezece;19 nouăsprezece;"
    "20 douăzeci, douăzeci și >;30 treizeci, treizeci și >;40 patruzeci, patruzeci și >;50 cincizeci, cincizeci și >;60 șaizeci, șaizeci și >;70 șaptezeci, șaptezeci și >;80 optzeci, optzeci și >;90 nouăzeci, nouăzeci și >;100 (o|una) sută;200 < sute;1000 o mie;2000 < mii;"
    "1000000 un milion;2000000 < milioane;1000000000 un miliard;2000000000 < miliarde",
    "hu": "0 nulla;1 egy;2 (kettő|két);3 három;4 négy;5 öt;6 hat;7 hét;8 nyolc;9 kilenc;10 tíz, tizen >;20 húsz, huszon >;30 harminc;40 negyven;50 ötven;60 hatvan;70 hetven;80 nyolcvan;90 kilencven;100 (száz|egy száz);200 < száz;1000 (ezer|egy ezer);2000 < ezer;"
    "1000000 egy millió;2000000 < millió;1000000000 egy milliárd;2000000000 < milliárd",
    "fi": "0 nolla;1 yksi;2 kaksi;3 kolme;4 neljä;5 viisi;6 kuusi;7 seitsemän;8 kahdeksan;9 yhdeksän;10 kymmenen, > toista;20 < kymmentä;100 sata;200 < sataa;1000 tuhat;2000 < tuhatta;1000000 miljoona;2000000 < miljoonaa;1000000000 miljardi;2000000000 < miljardia",
    "nb": "0 null;1 (en|ett|én);2 to;3 tre;4 fire;5 fem;6 seks;7 (sju|syv);8 åtte;9 ni;10 ti;11 elleve;12 tolv;13 tretten;14 fjorten;15 femten;16 seksten;17 sytten;18 atten;19 nitten;20 (tjue|tyve);30 (tretti|tredve);40 førti;50 femti;60 seksti;70 sytti;80 åtti;90 nitti;"
    "100 (hundre|ett hundre), (hundre|ett hundre) og >;200 < hundre, < hundre og >;1000 (tusen|ett tusen), (tusen|ett tusen) (|og) >;2000 < tusen, < tusen (|og) >;1000000 en million;2000000 < millioner;1000000000 en milliard;2000000000 < milliarder",
    "da": "0 nul;1 (en|et);2 to;3 tre;4 fire;5 fem;6 seks;7 syv;8 otte;9 ni;10 ti;11 elleve;12 tolv;13 tretten;14 fjorten;15 femten;16 seksten;17 sytten;18 atten;19 nitten;20 tyve, > og tyve;30 tredive, > og tredive;40 fyrre, > og fyrre;50 halvtreds, > og halvtreds;"
    "60 (tres|treds), > og (tres|treds);70 halvfjerds, > og halvfjerds;80 firs, > og firs;90 halvfems, > og halvfems;100 (hundrede|et hundrede), (hundrede|et hundrede) (og|) >;200 < hundrede, < hundrede (og|) >;1000 (tusind|et tusind), (tusind|et tusind) (|og) >;2000 < tusind, < tusind (|og) >;1000000 en million;2000000 < millioner;1000000000 en milliard;2000000000 < milliarder",
}
COUNT["ms"] = COUNT["id"].replace("delapan", "lapan").replace("(nol|kosong)", "(sifar|kosong)")
JOINED = ("zh", "ko", "yue")  # written without spaces between number words
FIX = {  # where two number words meet
    "es": [(r"\b(uno|una) (mil|millones)", r"un \2"), (r"veinti(uno|una) (mil|millones)", r"veintiún \2")],
    "de": [(r"\bein(s|e|en|em|er) (und|hundert|tausend)\b", r"ein \2")],
    "it": [(r"(vent|trent|quarant|cinquant|sessant|settant|ottant|novant)[ia] (un|ott)", r"\1\2"), (r"\bcento ott(o|anta)", r"cent ott\1"), (r"\b(un|una) mila", "uno mila")],
    "zh": [(r"(百|零|千|万)十", r"\1一十")],
    "ru": [(r"\b(один|одна|одно|одного|одной) тысячи?\b", "одна тысяча"), (r"\bдва (тысяч)и?\b", r"две \1и"), (r"\b(пять|шесть|семь|восемь|девять|десять|\w+дцать|сорок|\w+десят|девяносто|\w*сто|\w*сот|ста) тысячи\b", r"\1 тысяч")],
    "yue": [(r"(百|零|千|萬)十", r"\1一十")],
    "th": [(r"สิบ หนึ่ง\b", "สิบ เอ็ด")],
    "el": [(r"\b(ένα|ένας|μία|μια) χιλιάδες", "μία χιλιάδες"), (r"(τρία|τριών) χιλιάδες", "τρεις χιλιάδες"), (r"(τέσσερα|τεσσάρων) χιλιάδες", "τέσσερις χιλιάδες")],
    "ca": [(r"\b(una|u) (mil|milions)", r"un \2")],
    "ro": [(r"\b(doi) (sute|mii|milioane|miliarde)", r"două \2"), (r"(zeci|zeci și \w+|sut[ăe]) (mii|milioane|miliarde)", r"\1 de \2")],
    "vi": [(r"mươi năm\b", "mươi lăm"), (r"mươi một\b", "mươi mốt")],
}  # fmt: skip


@functools.lru_cache(maxsize=None)
def _rules(language: str) -> tuple[list[tuple[int, str, str]], dict[int, str]]:
    out, single = [], {}
    for entry in COUNT[language].split(";"):
        base, text = entry.strip().split(" ", 1)
        if base[0] == "=":
            single[int(base[1:])] = text
            continue
        exact, _, rest = text.partition(", ")
        out.append((int(base), exact, rest or (exact + (">" if language in JOINED else " >"))))
    return out, single


def _choices(text: str) -> list[str]:
    """ "a (b|c)" -> ["a b", "a c"]"""
    parts = re.split(r"\(([^)]*)\)", text)
    return _mix([p.split("|") if i % 2 else [p] for i, p in enumerate(parts)], "")


def _mix(parts: Sequence[Sequence[str]], glue: str = " ", most: int = MOST) -> list[str]:
    """Every combination of one choice per part, those nearest the front of their lists first."""
    parts = [list(dict.fromkeys(p)) for p in parts]
    out = [((), 0)]
    for p in parts:
        out = sorted(((c + (x,), rank + k) for c, rank in out for k, x in enumerate(p)), key=lambda z: z[1])[:most]
    return list(dict.fromkeys(" ".join(glue.join(c).split()) for c, _ in out))


@functools.lru_cache(maxsize=4096)
def count(n: int, language: str, most: int = 12) -> tuple[str, ...]:
    """The number in words, likeliest first."""
    rules, single = _rules(language)
    if n in single:
        return tuple(_choices(single[n]))
    base, exact, rest = max((r for r in rules if r[0] <= n), key=lambda r: r[0])
    power = 10 ** (len(str(base)) - 1)
    times, left = divmod(n, power) if base >= 100 or "<" in exact else (1, n - base)
    if language in ("zh", "yue") and 0 < left < power // 10:
        rest = rest.replace(">", "零>")
    if language == "vi" and power in (100, 1000) and 0 < left < 100 and left < power // 10:
        rest = rest.replace(">", ("không trăm " if power == 1000 else "") + ("(linh|lẻ) >" if left < 10 else ">"))
    out = []
    for text in _choices(rest if left else exact):
        parts = [list(count(times, language, most)) if p == "<" else list(count(left, language, most)) if p == ">" else [p] for p in re.split("([<>])", text)]
        out.append(_mix(parts, "", most))
    ranked = sorted(((i + k, t) for i, o in enumerate(out) for k, t in enumerate(o)), key=lambda z: z[0])
    found = [t for _, t in ranked]
    for pattern, by in FIX.get(language, ()):
        found = [re.sub(pattern, by, t) for t in found]
    if language in JOINED:
        found = [t.replace(" ", "") for t in found]
    return tuple(dict.fromkeys(found))[:most]


# What each language says around numbers. All values are choices, likeliest first, split by "|".
#   point: the decimal mark. minus, plus, to (a dash between numbers), per (a slash in a unit), and (an ampersand).
#   sign: signs written against a number, said after it. money: likewise, said after the amount; cent: the smaller coin.
#   unit: short forms, read so only after a number or a slash. short: short forms read so anywhere.
#   letters: names of the letters, for initials ("H5N1", "FBI"). month: words that make the number next to them a date.
#   hour: said between hours and minutes. full: after a full hour.
SAY = {
    "en": dict(
        point="point", minus="minus|negative|", plus="plus", to="to||through|dash|and", per="per|an|a|", and_="and", number="number", hour="", full="|o'clock|hundred",
        sign={"%": "percent", "°": "degrees|degree", "°C": "degrees celsius|degrees centigrade|celsius|degrees", "°F": "degrees fahrenheit|fahrenheit|degrees"},
        money={"$": "dollars|dollar|u s dollars", "€": "euros|euro", "£": "pounds|pound", "¥": "yen", "₹": "rupees", "₩": "won"}, cent="cents|cent|pence|p",
        unit={"km": "kilometers|kilometer|k|k m", "m": "meters|meter|million|m", "cm": "centimeters|centimeter", "mm": "millimeters|millimeter|mil|m m", "kg": "kilograms|kilogram|kilos|kilo|k g", "g": "grams|gram|g",
              "mg": "milligrams|milligram", "l": "liters|liter", "ml": "milliliters|milliliter|mils", "mi": "miles|mile", "ft": "feet|foot", "in": "in|inches|inch", "yd": "yards", "lb": "pounds|pound", "lbs": "pounds", "oz": "ounces|ounce",
              "h": "hours|hour|h", "hr": "hours|hour", "hrs": "hours", "min": "minutes|minute", "s": "seconds|second|s", "sec": "seconds", "ms": "milliseconds", "mph": "miles per hour|m p h|miles an hour", "kph": "kilometers per hour|k p h",
              "km2": "square kilometers|kilometers squared", "m2": "square meters|meters squared", "mm2": "square millimeters|millimeters squared|millimeter squared", "cm2": "square centimeters", "m3": "cubic meters",
              "ha": "hectares|hectare", "gb": "gigabytes|gigabyte|gigs|g b", "mb": "megabytes|megabyte|m b", "tb": "terabytes|t b", "kb": "kilobytes|k b", "hz": "hertz", "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz", "kw": "kilowatts", "mw": "megawatts", "w": "watts|w", "v": "volts|v",
              "k": "thousand|k", "bn": "billion", "x": "by|times|x", "pm": "p m", "am": "/eɪ/ /ɛ.m/", "p.m": "p m", "a.m": "/eɪ/ /ɛ.m/"},
        short={"mr": "mister", "mrs": "missus", "ms": "miz", "dr": "doctor|drive", "st": "saint|street", "prof": "professor", "vs": "versus", "etc": "et cetera", "jr": "junior", "sr": "senior", "no": "no|number", "nos": "numbers", "e.g": "e g|for example", "i.e": "i e|that is",
               "ft": "feet|featuring|fort", "mt": "mount", "gen": "general", "sen": "senator", "rep": "representative", "gov": "governor", "lt": "lieutenant", "col": "colonel", "sgt": "sergeant", "capt": "captain", "rev": "reverend", "ave": "avenue", "blvd": "boulevard", "rd": "road",
               "dept": "department", "inc": "incorporated|inc", "corp": "corporation|corp", "ltd": "limited", "co": "company|co", "approx": "approximately", "wwi": "world war one", "wwii": "world war two", "est": "established|est", "fig": "figure", "vol": "volume", "a.m": "/eɪ/ /ɛ.m/", "p.m": "p m", "&": "and", "#": "number|hash"},
        month="january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec",
        letters={"a": "/e.ɪ/", "b": "/b.i/", "c": "/s.i/", "d": "/d.i/", "e": "/i/", "f": "/ɛ.f/", "g": "/dʒ.i/", "h": "/e.ɪ.tʃ/", "i": "/a.ɪ/", "j": "/dʒ.e.ɪ/", "k": "/k.e.ɪ/", "l": "/ɛ.l/", "m": "/ɛ.m/", "n": "/ɛ.n/", "o": "/o.ʊ/", "p": "/p.i/", "q": "/k.j.u/",
                 "r": "/ɑ.ɹ/", "s": "/ɛ.s/", "t": "/t.i/", "u": "/j.u/", "v": "/v.i/", "w": "/d.ʌ.b.ə.l.j.u/", "x": "/ɛ.k.s/", "y": "/w.a.ɪ/", "z": "/z.i/|zed"},
    ),
    "es": dict(
        point="coma|punto|con", minus="menos|", plus="más", to="a|al||guion|y", per="por|", and_="y|and", number="número", hour="y|", full="|en punto|horas",
        sign={"%": "por ciento", "°": "grados|grado", "°C": "grados celsius|grados centígrados|grados", "°F": "grados fahrenheit|grados", "º": "|grados", "ª": ""},
        money={"$": "dólares|dólar|pesos", "US$": "dólares|dólares estadounidenses", "€": "euros|euro", "£": "libras", "¥": "yenes"}, cent="centavos|céntimos|centavo",
        unit={"km": "kilómetros|kilómetro", "m": "metros|metro", "cm": "centímetros|centímetro", "mm": "milímetros|milímetro", "kg": "kilogramos|kilos|kilogramo", "g": "gramos", "l": "litros", "h": "horas|hora|", "min": "minutos", "s": "segundos|segundo", "mi": "millas|milla", "mph": "millas por hora", "ha": "ha|hectáreas",
              "km2": "kilómetros cuadrados", "m2": "metros cuadrados", "mm2": "milímetros cuadrados", "m3": "metros cúbicos", "gb": "gigabytes|gigas", "mb": "megabytes|megas", "ghz": "gigahercios"},
        short={"jr": "júnior", "ee.uu": "estados unidos|e e u u", "eeuu": "estados unidos|e e u u", "sr": "señor", "sra": "señora", "dr": "doctor", "dra": "doctora", "ud": "usted", "uds": "ustedes", "etc": "etcétera", "a.c": "antes de cristo", "d.c": "después de cristo", "ee": "estados", "uu": "unidos", "n.º": "número", "nº": "número", "av": "avenida", "p.ej": "por ejemplo", "a.m": "a eme|de la mañana", "p.m": "pe eme|de la tarde", "&": "y|and"},
        month="enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
        letters=dict(zip("abcdefghijklmnopqrstuvwxyz", "a be ce de e efe ge hache i jota ca|ka ele eme ene o pe cu erre ese te u uve|ve|u uve_doble|doble_u|doble_ve equis i_griega|ye zeta".split(" "))),
    ),
    "fr": dict(
        point="virgule|point", minus="moins|", plus="plus", to="à|||tiret|et", per="par|", and_="et|and", number="numéro", hour="heures|heure|", full="heures|heure|",
        sign={"%": "pour cent", "°": "degrés|degré", "°C": "degrés celsius|degrés", "°F": "degrés fahrenheit|degrés", "º": "|degrés"},
        money={"$": "dollars|dollar", "€": "euros|euro", "£": "livres|livres sterling", "¥": "yens"}, cent="centimes|cents",
        unit={"km": "kilomètres|kilomètre", "m": "mètres|mètre", "cm": "centimètres", "mm": "millimètres|millimètre", "kg": "kilogrammes|kilos|kilogramme", "g": "grammes", "l": "litres", "h": "heures|heure", "min": "minutes", "s": "secondes|seconde", "mi": "milles", "mph": "milles à l'heure|miles par heure|miles à l'heure",
              "ha": "hectares", "km2": "kilomètres carrés", "m2": "mètres carrés", "mm2": "millimètres carrés", "m3": "mètres cubes", "go": "gigaoctets", "mo": "mégaoctets", "ghz": "gigahertz"},
        short={"jr": "junior", "sr": "sénior", "m": "monsieur|/ɛ.m/", "mm": "messieurs", "mme": "madame", "mlle": "mademoiselle", "dr": "docteur", "st": "saint", "ste": "sainte", "etc": "et cétéra", "av": "avant|avenue", "j.-c": "jésus christ", "n°": "numéro", "p.ex": "par exemple", "&": "et"},
        month="janvier février mars avril mai juin juillet août septembre octobre novembre décembre",
        letters=dict(zip("abcdefghijklmnopqrstuvwxyz", "/a/ /b.e/ /s.e/ /d.e/ /ə/ /ɛ.f/ /ʒ.e/ /a.ʃ/ /i/ /ʒ.i/ /k.a/ /ɛ.l/ /ɛ.m/ /ɛ.n/ /o/ /p.e/ /k.y/ /ɛ.ʁ/ /ɛ.s/ /t.e/ /y/ /v.e/ /d.u.b.l.ə.v.e/ /i.k.s/ /i.ɡ.ʁ.ɛ.k/ /z.ɛ.d/".split(" "))),
    ),
    "de": dict(
        point="komma|punkt", minus="minus|", plus="plus", to="bis||zu|strich|und", per="pro|die|in der|", and_="und|and", number="nummer", hour="uhr|", full="uhr|",
        sign={"%": "prozent", "°": "grad", "°C": "grad celsius|grad", "°F": "grad fahrenheit|grad"},
        money={"$": "dollar|u s dollar", "US$": "us dollar", "€": "euro", "£": "pfund", "¥": "yen"}, cent="cent",
        unit={"km": "kilometer|kilometern", "m": "meter|metern", "cm": "zentimeter", "mm": "millimeter|m m", "kg": "kilogramm|kilo", "g": "gramm", "l": "liter", "h": "stunde|stunden|h", "std": "stunden", "min": "minuten", "s": "sekunde|sekunden", "mi": "meilen", "mph": "meilen pro stunde", "ha": "hektar",
              "km2": "quadratkilometer|quadratkilometern", "m2": "quadratmeter|quadratmetern", "mm2": "quadratmillimeter|quadratmillimetern", "m3": "kubikmeter", "gb": "gigabyte", "mb": "megabyte", "ghz": "gigahertz", "mio": "millionen", "mrd": "milliarden", "km/h": "kah emm hah|kilometer pro stunde|stundenkilometer|kilometern pro stunde|kilometer die stunde|kilometer in der stunde"},
        short={"jr": "junior", "sr": "senior", "z.b": "zum beispiel", "d.h": "das heißt", "usw": "und so weiter", "dr": "doktor", "prof": "professor", "nr": "nummer", "bzw": "beziehungsweise", "ca": "zirka", "v.chr": "vor christus", "n.chr": "nach christus", "st": "sankt", "str": "straße", "hr": "herr", "fr": "frau", "u.a": "unter anderem", "evtl": "eventuell", "&": "und"},
        month="januar februar märz april mai juni juli august september oktober november dezember jahrhundert jahrhunderts",
        letters=dict(zip("abcdefghijklmnopqrstuvwxyz", "ah beh zeh deh eh eff geh hah ih jott kah ell emm enn oh peh kuh err ess teh uh fau weh iks üpsilon zett".split(" "))),
    ),
    "it": dict(
        point="virgola|punto", minus="meno|", plus="più", to="a||al|trattino|e", per="al|all'|per|", and_="e|and", number="numero", hour="e|", full="|in punto",
        sign={"%": "per cento|percento", "°": "gradi|grado|", "°C": "gradi celsius|gradi centigradi|gradi", "°F": "gradi fahrenheit|gradi"},
        money={"$": "dollari|dollaro", "US$": "dollari", "€": "euro", "£": "sterline", "¥": "yen"}, cent="centesimi",
        unit={"km": "chilometri|chilometro", "m": "metri|metro", "cm": "centimetri", "mm": "millimetri|millimetro", "kg": "chilogrammi|chili", "g": "grammi", "l": "litri", "h": "ora|ore", "min": "minuti", "s": "secondo|secondi", "mi": "miglia", "mph": "miglia orarie|miglia all'ora", "ha": "ha|ettari",
              "km2": "chilometri quadrati", "m2": "metri quadrati", "mm2": "millimetri quadrati", "m3": "metri cubi", "gb": "gigabyte", "mb": "megabyte", "ghz": "gigahertz"},
        short={"jr": "iunior", "sr": "senior", "sig": "signor", "dott": "dottor", "dr": "dottor", "prof": "professor", "ecc": "eccetera", "a.c": "avanti cristo", "d.c": "dopo cristo", "n": "numero|enne", "s": "san", "&": "e|and"},
        month="gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
        letters=dict(zip("abcdefghijklmnopqrstuvwxyz", "a bi ci di e effe gi acca i i_lunga|gei cappa elle emme enne o pi cu erre esse ti u vu|vi doppia_vu|vu_doppia ics ipsilon zeta".split(" "))),
    ),
    "pt": dict(
        point="vírgula|ponto", minus="menos|", plus="mais", to="a|até||traço|e", per="por|", and_="e|and", number="número", hour="e|horas e|horas|", full="horas|",
        sign={"%": "por cento", "°": "graus|grau|", "°C": "graus celsius|graus centígrados|graus", "°F": "graus fahrenheit|graus", "º": "|graus", "ª": ""},
        money={"$": "dólares|dólar", "US$": "dólares|dólares americanos", "R$": "reais|real", "€": "euros|euro", "£": "libras", "¥": "ienes"}, cent="centavos",
        unit={"km": "quilômetros|quilômetro", "m": "metros|metro", "cm": "centímetros", "mm": "milímetros|milímetro", "kg": "quilogramas|quilos|quilograma", "g": "gramas", "l": "litros", "h": "horas|hora", "min": "minutos", "s": "segundos|segundo", "mi": "milhas", "mph": "milhas por hora", "ha": "hectares",
              "km2": "quilômetros quadrados", "m2": "metros quadrados", "mm2": "milímetros quadrados", "m3": "metros cúbicos", "gb": "gigabytes", "mb": "megabytes", "ghz": "gigahertz"},
        short={"jr": "júnior", "sr": "senhor", "sra": "senhora", "dr": "doutor", "dra": "doutora", "etc": "etcétera", "a.c": "antes de cristo", "d.c": "depois de cristo", "n.º": "número", "nº": "número", "av": "avenida", "&": "e|and"},
        month="janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
        letters=dict(zip("abcdefghijklmnopqrstuvwxyz", "a bê cê dê e efe gê agá i jota cá ele eme ene o pê quê erre esse tê u vê dáblio xis ípsilon zê".split(" "))),
    ),
    "ru": dict(
        point="и|запятая|точка", minus="минус|", plus="плюс", to="|до|тире|на|и", per="в|на|", and_="и", number="номер", hour="|часов", full="|часов|ровно",
        sign={"%": "процентов|процента|процент|процентам|процентах", "°": "градусов|градуса|градус", "°C": "градусов цельсия|градусов|градуса цельсия", "°F": "градусов по фаренгейту|градусов фаренгейта|градусов"},
        money={"$": "долларов|доллара|доллар", "€": "евро", "£": "фунтов", "₽": "рублей|рубля|рубль"}, cent="центов|копеек",
        unit={"км": "километров|километра|километры|километр", "м": "метров|метра|метры|метр", "см": "сантиметров|сантиметра", "мм": "миллиметров|миллиметра|миллиметры", "кг": "килограммов|килограмма|килограмм", "г": "граммов|года|году|год", "л": "литров|литра", "ч": "час|часов|часа", "мин": "минут|минуты", "с": "секунду|секунд|секунды",
              "га": "гектаров|гектара", "миль": "миль", "км2": "квадратных километров|квадратного километра", "м2": "квадратных метров", "мм2": "квадратных миллиметров", "кв": "квадратных|квадратного", "млн": "миллионов|миллиона", "млрд": "миллиардов|миллиарда", "тыс": "тысяч|тысячи", "руб": "рублей|рубля", "гг": "годов|годы|годах"},
        short={"сша": "сэшэа|сша", "ссср": "эсэсэсэр", "фбр": "фэбээр", "мгу": "эмгэу", "рф": "эрэф", "т.д": "так далее", "т.п": "тому подобное", "т.е": "то есть", "им": "имени", "г": "года|году|город", "гг": "годов|годы", "в": "в|веке|века|век", "вв": "веков|века", "н.э": "нашей эры", "др": "другие|других", "св": "святой", "ул": "улица", "&": "и|энд"},
        month="января февраля марта апреля мая июня июля августа сентября октября ноября декабря",
        letters={**dict(zip("абвгдежзийклмнопрстуфхцчшщэюя", "а бэ вэ гэ дэ е жэ зэ и и_краткое ка|кэ эль|эл эм эн о пэ эр эс тэ у эф ха цэ че ша ща э ю я".split(" "))),
                 **dict(zip("abcdefghijklmnopqrstuvwxyz", "а|эй бэ|би цэ|си дэ|ди е|и эф гэ|джи аш|эйч и|ай йот|джей ка|кей эль|эл эм эн о|оу пэ|пи ку|кью эр|ар эс тэ|ти у|ю вэ|ви дубль_вэ|дабл_ю икс игрек|уай зэт|зэд".split(" ")))},
    ),
    "zh": dict(
        point="点", minus="负|减|", plus="加", to="到|至||比|杠", per="每|", and_="和", number="号", hour="点", full="点|点钟|点整",
        sign={"%": "", "°": "度", "°C": "摄氏度|度", "°F": "华氏度|度", "℃": "摄氏度|度", "℉": "华氏度|度"},
        money={"$": "美元|元", "€": "欧元", "£": "英镑", "¥": "元|块", "￥": "元|块"}, cent="分",
        unit={"km": "公里|千米", "m": "米", "cm": "厘米", "mm": "毫米", "kg": "公斤|千克", "g": "克", "km2": "平方公里", "m2": "平方米", "mm2": "平方毫米"},
        short={}, month="", letters={},
    ),
    "ko": dict(
        point="점|쩜", minus="마이너스|", plus="플러스", to="에서|다시||대|내지", per="퍼|매|", and_="앤드", number="번호", hour="시", full="시|시정각",
        sign={"%": "퍼센트|프로", "°": "도", "°C": "도|섭씨도", "°F": "도", "℃": "도", "℉": "도"},
        money={"$": "달러", "€": "유로", "£": "파운드", "¥": "엔", "₩": "원"}, cent="센트",
        unit={"km": "킬로미터|키로미터|킬로", "m": "미터", "cm": "센티미터|센치미터", "mm": "밀리미터|미리미터", "kg": "킬로그램|키로그램|킬로", "g": "그램", "km2": "제곱킬로미터|평방킬로미터", "m2": "제곱미터|평방미터", "mm2": "제곱밀리미터|평방밀리미터", "km/h": "킬로미터|킬로미터퍼아워", "l": "리터", "mph": "마일"},
        short={}, month="",
        letters=dict(zip("abcdefghijklmnopqrstuvwxyz", "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 제트".split(" "))),
    ),
    "nl": dict(point="komma|punt", minus="min|", plus="plus", to="tot||streepje|en", per="per|", and_="en", number="nummer", hour="uur|", full="uur|",
        sign={"%": "procent", "°": "graden", "°C": "graden celsius|graden", "°F": "graden fahrenheit|graden"}, money={"$": "dollar", "€": "euro", "£": "pond"}, cent="cent",
        unit={"km": "kilometer", "m": "meter", "cm": "centimeter", "mm": "millimeter", "kg": "kilogram|kilo", "g": "gram", "l": "liter", "u": "uur", "km2": "vierkante kilometer", "m2": "vierkante meter"},
        short={"dhr": "de heer", "mevr": "mevrouw", "dr": "dokter", "bijv": "bijvoorbeeld", "enz": "enzovoort", "nr": "nummer", "&": "en"},
        month="januari februari maart april mei juni juli augustus september oktober november december", letters={}),
    "sv": dict(point="komma|punkt", minus="minus|", plus="plus", to="till||streck|och", per="per|i|", and_="och", number="nummer", hour="|och", full="",
        sign={"%": "procent", "°": "grader", "°C": "grader celsius|grader", "°F": "grader fahrenheit|grader"}, money={"$": "dollar", "€": "euro", "£": "pund"}, cent="cent",
        unit={"km": "kilometer", "m": "meter", "cm": "centimeter", "mm": "millimeter", "kg": "kilo|kilogram", "g": "gram", "l": "liter", "h": "timmen", "tim": "timmen", "km2": "kvadratkilometer", "m2": "kvadratmeter"},
        short={"dr": "doktor", "nr": "nummer", "kl": "klockan", "bl.a": "bland annat", "t.ex": "till exempel", "osv": "och så vidare", "&": "och"},
        month="januari februari mars april maj juni juli augusti september oktober november december", letters={}),
    "tr": dict(point="virgül|nokta", minus="eksi|", plus="artı", to="||ile|tire", per="bölü|", and_="ve", number="numara", hour="", full="", sign={"°": "derece", "°C": "derece|santigrat derece", "°F": "fahrenhayt|derece fahrenhayt"},
        money={"$": "dolar", "€": "avro|euro", "£": "sterlin", "₺": "lira"}, cent="sent",
        unit={"km": "kilometre", "m": "metre", "cm": "santimetre", "mm": "milimetre", "kg": "kilogram|kilo", "g": "gram", "km2": "kilometrekare|kilometre kare", "m2": "metrekare"}, short={"dr": "doktor", "vb": "ve benzeri", "&": "ve"}, month="", letters={}),
    "vi": dict(point="phẩy|chấm", minus="âm|trừ|", plus="cộng", to="đến||tới|gạch", per="trên|một|", and_="và", number="số", hour="giờ", full="giờ", sign={"%": "phần trăm", "°": "độ", "°C": "độ xê|độ", "°F": "độ ép|độ"},
        money={"$": "đô la|đô", "€": "ơ rô", "£": "bảng"}, cent="xen", unit={"km": "ki lô mét|cây số", "m": "mét", "cm": "xăng ti mét", "mm": "mi li mét", "kg": "ki lô gam|cân", "km2": "ki lô mét vuông", "m2": "mét vuông", "h": "giờ"}, short={"&": "và"}, month="", letters={}),
    "id": dict(point="koma|titik", minus="minus|", plus="plus|tambah", to="sampai|hingga||strip", per="per|", and_="dan", number="nomor", hour="|lewat", full="", sign={"%": "persen", "°": "derajat", "°C": "derajat celsius|derajat", "°F": "derajat fahrenheit"},
        money={"$": "dolar", "Rp": "rupiah", "€": "euro"}, cent="sen", unit={"km": "kilometer", "m": "meter", "cm": "sentimeter", "mm": "milimeter", "kg": "kilogram", "g": "gram", "km2": "kilometer persegi"}, short={"&": "dan"}, month="", letters={}),
    "sw": dict(point="nukta|pointi", minus="hasi|", plus="jumlisha", to="hadi|mpaka||kwa", per="kwa|", and_="na", number="nambari", hour="na|", full="", sign={"%": "asilimia", "°": "digrii"}, money={"$": "dola", "€": "euro"}, cent="senti", unit={"km": "kilomita", "m": "mita", "kg": "kilo|kilogramu"}, short={"&": "na"}, month="", letters={}),
    "cs": dict(point="celá|celých|celé|čárka", minus="minus|", plus="plus", to="až||do|pomlčka", per="za|", and_="a", number="číslo", hour="|hodin", full="|hodin", sign={"%": "procent|procenta|procento", "°": "stupňů", "°C": "stupňů celsia|stupňů", "°F": "stupňů fahrenheita"},
        money={"$": "dolarů|dolary", "€": "eur|euro", "Kč": "korun"}, cent="centů", unit={"km": "kilometrů|kilometry|kilometr", "m": "metrů|metry|metr", "cm": "centimetrů", "mm": "milimetrů|milimetry", "kg": "kilogramů|kilogramy|kilo", "g": "gramů", "h": "hodinu|hodin", "km2": "kilometrů čtverečních|čtverečních kilometrů"},
        short={"&": "a", "č": "číslo", "tzv": "takzvaný"}, month="ledna února března dubna května června července srpna září října listopadu prosince století", letters={}),
}  # fmt: skip


def _brief(point: str, percent: str, degrees: str, to: str, per: str, and_: str, number: str, hour: str, dollar: str, euro: str, units: str, short: str = "") -> dict:
    """The least that is said around numbers. units: km, m, cm, mm, kg, square and hour, split by spaces."""
    km, m, cm, mm, kg, square, h = units.split()
    both = lambda a: "|".join(f"{u} {q[1:]}" if q[0] == "~" else f"{q} {u}" for q in square.split("|") for u in a.split("|"))
    return dict(point=point, minus="minus|", plus="plus", to=to, per=per, and_=and_, number=number, hour=hour, full=hour, sign={"%": percent, "°": degrees, "°C": f"{degrees}|{degrees} celsius", "°F": f"{degrees}|{degrees} fahrenheit"},
                money={"$": dollar, "€": euro}, cent="cent", unit={"km": km, "m": m, "cm": cm, "mm": mm, "kg": kg, "h": h, "km2": both(km), "m2": both(m)}, short={"&": and_, **dict(x.split(":") for x in short.split(";") if x)}, month="", letters={})  # fmt: skip


SAY |= {
    "th": {**_brief("จุด", "เปอร์เซ็นต์", "องศา", "ถึง||ขีด", "ต่อ|", "และ", "เลข", "นาฬิกา", "ดอลลาร์", "ยูโร", "กิโลเมตร|กิโล เมตร เซนติเมตร|เซ็น มิลลิเมตร|มิล กิโลกรัม|กิโล ตาราง ชั่วโมง"), "money": {"$": "ดอลลาร์", "€": "ยูโร", "฿": "บาท"}},
    "el": _brief("κόμμα", "τοις εκατό", "βαθμοί|βαθμούς", "έως|με||μέχρι", "ανά|την|", "και", "αριθμός", "και|", "δολάρια", "ευρώ", "χιλιόμετρα μέτρα εκατοστά χιλιοστά κιλά τετραγωνικά ώρες|ώρα", "κ:κύριος;κα:κυρία;π.χ:παραδείγματος χάριν|προ χριστού;μ.χ:μετά χριστόν;κ.λπ:και λοιπά"),
    "pl": _brief("przecinek|i", "procent|procenta", "stopni|stopnie", "do||kreska", "na|", "i", "numer", "|godzina", "dolarów|dolary", "euro", "kilometrów|kilometry|kilometr metrów|metry|metr centymetrów|centymetry milimetrów|milimetry kilogramów|kilogramy|kilo ~kwadratowych godzinę|godzin", "dr:doktor;np:na przykład;itd:i tak dalej;nr:numer"),
    "uk": _brief("кома|цілих", "відсотків|відсотки|відсоток", "градусів", "до||тире", "на|", "і", "номер", "|годин", "доларів", "євро", "кілометрів|кілометри метрів|метри сантиметрів міліметрів кілограмів квадратних годину|годин"),
    "ca": _brief("coma", "per cent", "graus", "a||guió", "per|", "i", "número", "i|", "dòlars", "euros", "quilòmetres metres centímetres mil·límetres quilos|quilograms ~quadrats hora|hores", "sr:senyor;sra:senyora;dr:doctor;etc:etcètera"),
    "gl": _brief("coma|con", "por cento", "graos", "a||ata", "por|", "e", "número", "e|", "dólares", "euros", "quilómetros metros centímetros milímetros quilos|quilogramos ~cadrados hora|horas", "sr:señor;sra:señora;dr:doutor;etc:etcétera"),
    "ro": _brief("virgulă", "la sută|procente", "grade", "până la||la", "pe|", "și", "numărul", "și|", "dolari", "euro", "kilometri|de_kilometri metri|de_metri centimetri milimetri kilograme ~pătrați oră|ore", "dl:domnul;dna:doamna;dr:doctor;etc:etcetera;nr:numărul"),
    "hu": _brief("egész|vessző", "százalék", "fok", "||től|tól", "per|", "és", "szám", "óra|", "dollár", "euró", "kilométer méter centiméter milliméter kilogramm|kiló négyzet óra", "dr:doktor;stb:és a többi;kb:körülbelül;pl:például"),
    "fi": _brief("pilkku", "prosenttia", "astetta", "||viiva", "per|", "ja", "numero", "|ja", "dollaria", "euroa", "kilometriä metriä senttimetriä|senttiä millimetriä|milliä kilogrammaa|kiloa neliö tunnissa|tuntia"),
    "nb": _brief("komma", "prosent", "grader", "til||strek", "per|i|", "og", "nummer", "|og", "dollar", "euro", "kilometer|kilometer meter centimeter|cm millimeter kilo|kilogram kvadrat timen|timer", "kl:klokka;bl.a:blant annet;f.eks:for eksempel;osv:og så videre;nr:nummer;dr:doktor"),
    "da": _brief("komma", "procent", "grader", "til||streg", "i|per|", "og", "nummer", "|og", "dollar", "euro", "kilometer meter centimeter millimeter kilo|kilogram kvadrat timen|timer", "kl:klokken;bl.a:blandt andet;f.eks:for eksempel;osv:og så videre;nr:nummer;dr:doktor"),
}  # fmt: skip
SAY["ms"] = {**SAY["id"], "point": "perpuluhan", "sign": {**SAY["id"]["sign"], "%": "peratus"}, "money": {"$": "dolar", "RM": "ringgit", "€": "euro"}, "hour": "", "short": {"&": "dan"}}
SAY["zh"]["letters"] = SAY["en"]["letters"]
SAY["ru"]["unit"] |= {a: SAY["ru"]["unit"][b] for a, b in (("km", "км"), ("m", "м"), ("cm", "см"), ("mm", "мм"), ("kg", "кг"), ("km2", "км2"), ("m2", "м2"))}
_TRADITIONAL = str.maketrans("点负减号钟两万亿摄华欧镑块厘别个", "點負減號鐘兩萬億攝華歐鎊塊厘別個")
SAY["yue"] = {k: v.translate(_TRADITIONAL) if isinstance(v, str) else {a: b.translate(_TRADITIONAL) for a, b in v.items()} if k != "letters" else v for k, v in SAY["zh"].items()}
for _language, _name, _said in (("sv", "kr", "kronor|krona"), ("nb", "kr", "kroner|krone"), ("da", "kr", "kroner|krone"), ("pl", "zł", "złotych|złote|złoty"),
                                ("uk", "грн", "гривень|гривні|гривня"), ("vi", "đ", "đồng"), ("tr", "TL", "lira|türk lirası")):  # fmt: skip
    SAY[_language]["money"][_name] = _said
SAY["uk"]["unit"] |= {"млн": "мільйонів|мільйони|мільйон", "млрд": "мільярдів|мільярди|мільярд"}
POINT = "en zh yue ko th sw ms".split()  # languages that write 2.5; the others write 2,5
_PERCENT = {"zh": "百分之<", "yue": "百分之<", "tr": "yüzde <", "sw": "asilimia <"}  # languages that say it first
_PAIRS = {  # short forms written as two tokens
    "es": {("a", "c"): ("antes de", "cristo"), ("d", "c"): ("después de", "cristo"), ("a", "m"): ("a", "eme"), ("p", "m"): ("pe", "eme"), ("ee", "uu"): ("estados", "unidos")},
    "it": {("a", "c"): ("avanti", "cristo"), ("d", "c"): ("dopo", "cristo")},
    "pt": {("a", "c"): ("antes de", "cristo"), ("d", "c"): ("depois de", "cristo")},
    "fr": {("av", "j.-c"): ("avant", "jésus christ"), ("apr", "j.-c"): ("après", "jésus christ")},
    "de": {("v", "chr"): ("vor", "christus"), ("n", "chr"): ("nach", "christus"), ("z", "b"): ("zum", "beispiel"), ("d", "h"): ("das", "heißt"), ("u", "a"): ("unter", "anderem")},
}  # fmt: skip
NOTE = re.compile(r"(?<=\S)(?:\[\d{1,3}\])+(?=\W*$)|(?<=[^\W\d_]{3})[⁰¹²³⁴⁵⁶⁷⁸⁹]+(?=\W*$)|(?<=[^\W\d_][^\w\s])[⁰¹²³⁴⁵⁶⁷⁸⁹]+$")  # city.[1], city¹: the number of a footnote
_POWERS = str.maketrans("²³№", "23#")
_MILLION = {"en": "million", "de": "millionen", "nl": "miljoen", "fr": "millions|million", "es": "millones|millón", "pt": "milhões|milhão", "it": "milioni|milione", "ko": "백만", "ru": "миллионов|миллиона|миллион"}
_TO_THE = {"en": ("squared", "cubed"), "de": ("hoch zwei", "hoch drei"), "fr": ("au carré", "au cube"), "es": ("al cuadrado", "al cubo"), "it": ("al quadrato", "al cubo"), "pt": ("ao quadrado", "ao cubo")}
_OF = {"es": "de ", "pt": "de ", "fr": "de ", "it": "di "}  # tres millones de dólares
_UNDOTTED = {"fr": "mme mlle dr st ste", "es": "dr dra", "pt": "dr dra", "de": "dr"}  # short forms often written without their dot: Mme Dupont
SPOKEN = "%‰$€£¥￥₹₩₽₺°º℃℉&+=#"
_PIECE = re.compile(r"(?P<num>\d+(?:[.,:'’]\d+)*)|(?P<word>[^\W\d_]+(?:[.'’][^\W\d_]+)*)|(?P<sign>[%s])|(?P<dash>[-–—−~～〜])|(?P<slash>/)" % re.escape(SPOKEN))
_SCALE = re.compile(r"^(mi|bi|tri)l(l?[ijy][oóõauü]|l[oó]n|h[ãõ])|^mil$|^мил|^міль|^млн|^млрд|^mrd|^mio|^mln|^bn$|^thousand|^tausend|^triệu|^tỷ|^juta|^miliar|^tisíc")
_WORDLIKE = re.compile(r"^(?!.*[^AEIOUYАЕЁИОУЫЭЮЯ]{3})(?=.*[AEIOUYАЕЁИОУЫЭЮЯ])(.{4,}|[^AEIOUYАЕЁИОУЫЭЮЯ]?[AEIOUYАЕЁИОУЫЭЮЯ][^AEIOUYАЕЁИОУЫЭЮЯ][AEIOUYАЕЁИОУЫЭЮЯ]?)$")  # initials that may be said as a word: NATO, UNO, not NBA
_VOWELS = re.compile("[AEIOUYÄÖÜÅÆØАЕЁИОУЫЭЮЯІЇЄΑΕΗΙΟΥΩ]")
_ROMAN = re.compile(r"^(?=[IVXLCDM])M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
LANGUAGES = tuple(sorted(SAY))


def _ways(text: str) -> list[str]:
    return [w.replace("_", " ") for w in text.split("|")]


def _digits(text: str, language: str) -> list[str]:
    glue = "" if language in JOINED else " "
    out = [glue.join(count(int(c), language)[0] for c in text)]
    if "0" in text and language == "en":
        out = [out[0].replace("zero", "oh"), out[0]]
    if language == "ko":  # telephone and room numbers
        out.append(out[0].replace("영", "공"))
    if language == "zh" and "1" in text:
        out.append(out[0].replace("一", "幺"))
    return out


def _in_pairs(n: int, language: str) -> list[str]:
    """1989 as nineteen eighty-nine, neunzehnhundertneunundachtzig, dix-neuf cent quatre-vingt-neuf."""
    high, low = divmod(n, 100)
    if not (1000 < n < 10000) or high % 10 == 0 and language != "en":
        return []
    first, rest = count(high, language)[0], list(count(low, language, 3)) if low else [""]
    if language == "en":
        if not low:
            return [f"{first} hundred"]
        pairs = [f"{first} oh {rest[0]}"] if low < 10 else [f"{first} {rest[0]}"]
        return pairs + [f"{first} hundred {rest[0]}", f"{first} hundred and {rest[0]}"]
    hundred = {"de": ["hundert", "hundert und"], "nl": ["honderd", ""], "sv": ["hundra"], "nb": ["hundre", ""], "da": ["hundrede", "hundrede og"], "fr": ["cent", "cente"], "cs": ["set"]}.get(language)
    return [f"{first} {h} {r}" for r in rest for h in hundred] if hundred and high < 20 else []


def _whole(text: str, language: str) -> list[str]:
    """A run of digits: as a year, as an amount, digit by digit."""
    n = int(text)
    if len(text) > 1 and text[0] == "0" or len(text) > 9:
        return _digits(text, language) + (list(count(n, language, 3)) if len(text) < 4 else [])
    amount = list(count(n, language))
    digits = _digits(text, language) if len(text) > 4 or len(text) > 2 and language in ("en", *JOINED) else []
    if len(text) == 4:
        pairs = _in_pairs(n, language)
        if language in ("zh", "yue"):
            return digits + amount
        if language == "en" and 2000 <= n < 2010 or language == "sv" and n >= 2000 or language == "fr":
            return amount + pairs + digits
        return pairs + amount + digits
    if len(text) == 3 and language == "en" and n % 100:
        low = n % 100
        return amount + [f"{count(n // 100, language)[0]} {'oh ' if low < 10 else ''}{count(low, language)[0]}"] + digits
    if n == 2 and language in ("zh", "yue"):  # 2个: 两个
        return amount + ["两" if language == "zh" else "兩"]
    if n == 1 and language in ("es", "it", "pt", "fr"):  # el 1 de enero
        return amount + _ordinal(1, language)
    return amount + digits


def _clock(hour: int, minute: int, language: str) -> list[str]:
    say = SAY[language]
    marks, h = _ways(say["hour"]), list(count(hour, language, 3))
    if language == "ko":
        h = _native(hour) + h
    if language in ("zh", "yue") and hour == 2:
        h = ["两" if language == "zh" else "兩"] + h
    zero = count(0, language)[0]
    if minute == 0:
        return _mix([h, _ways(say["full"]) + [f"{marks[0]} {zero}"] + ([f"{zero} {zero}"] if language not in JOINED else [])])
    m = [f"oh {count(minute, language)[0]}"] if language == "en" and minute < 10 else []
    m += list(count(minute, language, 3)) + ([f"{count(0, language)[0]} {count(minute, language)[0]}"] if minute < 10 else [])
    m += {30: {"es": ["media"], "it": ["mezza", "mezzo"], "pt": ["meia"], "fr": ["demie"], "ko": ["반"], "zh": ["半"], "yue": ["半"], "tr": ["buçuk"]}, 15: {"es": ["cuarto"], "it": ["un quarto"], "fr": ["quart"]}}.get(minute, {}).get(language, [])
    end = ["분", ""] if language == "ko" else ["", "分"] if language in ("zh", "yue") else ["นาที", ""] if language == "th" else ["", "минут"] if language == "ru" else [""]
    return _mix([h, marks, m, end])


MOST_PARTS = 20


def _number(text: str, language: str) -> list[str]:
    """A written number with its separators, every way it can be read."""
    say = SAY[language]
    if len(re.findall(r"\D", text)) > MOST_PARTS:  # a table without spaces is no number
        return [" ".join(w for p in re.findall(r"\d+", text) for w in _whole(p, language)[:1])]
    mark = "." if language in POINT else ","
    if ":" in text:
        a, b, *more = [p for p in re.split("[:.,]", text) if p]
        if int(a) < 25 and len(b) == 2 and int(b) < 60:
            out = _clock(int(a), int(b), language)
            return _mix([out, _whole(more[0], language)]) if more else out
        return _mix([_whole(a, language), ["", *_ways(say["to"])], _whole(b, language)])
    if re.fullmatch(r"\d+", text):
        return _whole(text, language)
    out: list[str] = []
    if re.fullmatch(r"\d{1,3}(?:([.,'’])\d{3})(?:\1\d{3})*", text):
        n = int(re.sub(r"\D", "", text))
        out = list(count(n, language)) + ([w for w in _in_pairs(n, language) if n % 100 == 0] if language == "en" else [])
        if len(re.findall(r"\D", text)) > 1:
            return out
    whole, sep, rest = re.match(r"(.*?)([.,'’])(\d+)$", text).groups()
    if re.search(r"\D", whole):
        if sep in ".," and re.fullmatch(r"\d{1,3}(?:[.,'’]\d{3})+", whole):  # 1,234.5
            first = list(count(int(re.sub(r"\D", "", whole)), language, 4))
        else:  # 1.2.3
            first = _number(whole, language)
    else:
        first = list(count(int(whole), language, 4)) + (["", *_digits("0", language)] if whole == "0" else [])
    after = _digits(rest, language) + (list(count(int(rest), language, 4)) if len(rest) < 4 and rest[0] != "0" else [])
    point = _mix([list(dict.fromkeys(first)), _ways(say["point"]) + [""], after], "" if language in JOINED else " ")
    if language == "ru" and len(rest) < 3 and int(rest):  # 2,8: две целых восемь десятых
        point += _mix([[re.sub(r"два$", "две", re.sub(r"один$", "одна", first[0]))], ["целых", "целая"], [re.sub(r"два$", "две", re.sub(r"один$", "одна", count(int(rest), "ru")[0]))], ["десятых", "десятая"] if len(rest) == 1 else ["сотых"]], most=2)
    out = point + out if out and sep == mark else out + point
    if len(rest) == 2 and whole.isdigit() and int(whole) < 25 and int(rest) < 60 and language not in ("en", *JOINED):
        out = _mix([out + _clock(int(whole), int(rest), language)])
    return out


_NATIVE = ("", "한 하나", "두 둘", "세 셋 석", "네 넷 넉", "다섯", "여섯", "일곱", "여덟", "아홉")
_NATIVE_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")


def _native(n: int) -> list[str]:
    """Korean's own numbers, used with most counting words: 두 개, 스물다섯 살."""
    if not 0 < n < 100:
        return []
    if n == 20:
        return ["스무", "스물"]
    return [_NATIVE_TENS[n // 10] + u for u in _NATIVE[n % 10].split()] or [_NATIVE_TENS[n // 10]]


_ORDINAL = {
    "en": {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"},
    "de": {"eins": "erst", "ein": "erst", "drei": "dritt", "sieben": "siebt", "acht": "acht"},
    "fr": {"un": "unième", "quatre": "quatrième", "cinq": "cinquième", "neuf": "neuvième", "onze": "onzième", "deux": "deuxième", "vingt": "vingtième", "six": "sizième", "dix": "dizième", "trente": "trentième", "mille": "millième"},
    "nl": {"een": "eerste", "één": "eerste", "drie": "derde", "acht": "achtste"},
    "sv": {"ett": "första", "en": "första", "två": "andra", "tre": "tredje", "fyra": "fjärde", "fem": "femte", "sex": "sjätte", "sju": "sjunde", "åtta": "åttonde", "elva": "elfte", "tolv": "tolfte"},
}  # fmt: skip
_FIRST = {
    "es": "primer(o|a|) segund(o|a) tercer(o|a|) cuart(o|a) quint(o|a) sext(o|a) séptim(o|a) octav(o|a) noven(o|a) décim(o|a)".split(),
    "it": "prim(o|a) second(o|a) terz(o|a) quart(o|a) quint(o|a) sest(o|a) settim(o|a) ottav(o|a) non(o|a) decim(o|a)".split(),
    "pt": "primeir(o|a) segund(o|a) terceir(o|a) quart(o|a) quint(o|a) sext(o|a) sétim(o|a) oitav(o|a) non(o|a) décim(o|a)".split(),
}  # fmt: skip
_RU = {1: "перв", 2: "втор", 4: "четвёрт", 5: "пят", 6: "шест", 7: "седьм", 8: "восьм", 9: "девят", 10: "десят", 40: "сороков", 50: "пятидесят", 60: "шестидесят", 70: "семидесят", 80: "восьмидесят", 90: "девяност",
       100: "сот", 200: "двухсот", 300: "трёхсот", 400: "четырёхсот", 500: "пятисот", 600: "шестисот", 700: "семисот", 800: "восьмисот", 900: "девятисот", 1000: "тысячн", 2000: "двухтысячн"}  # fmt: skip
_CS = {1: "prvn", 2: "druh", 3: "třet", 4: "čtvrt", 5: "pát", 6: "šest", 7: "sedm", 8: "osm", 9: "devát", 10: "desát", 20: "dvacát", 30: "třicát", 40: "čtyřicát", 50: "padesát", 60: "šedesát", 70: "sedmdesát", 80: "osmdesát", 90: "devadesát"}


def _ordinal(n: int, language: str, hint: str = "") -> list[str]:
    """The number as an ordinal. hint: the ending or the next word, where they say which form."""
    if n < 1 or language in JOINED:
        return []
    words = [w.split() for w in count(n, language, 2)]
    if language in ("en", "fr", "nl", "sv", "de"):
        out = []
        for *head, last in words:
            o = _ORDINAL[language].get(last)
            if o is None:
                if language == "en":
                    o = last[:-1] + "ieth" if last.endswith("y") else last + "th"
                elif language == "fr":
                    o = last.rstrip("e") + "ième"
                elif language == "nl":
                    o = last + ("ste" if n % 100 > 19 or n % 100 == 0 else "de")
                elif language == "sv":
                    o = last + ("de" if last[-1] == "n" or last == "hundra" else "nde")
                else:
                    o = last + ("st" if n % 100 > 19 or n % 100 == 0 else "t")
            out.append(" ".join([*head, o]))
        if language == "fr" and n == 1:
            return ["premier", "première"]
        if language == "de":
            return [o + e for o in out[:1] for e in ("en", "e", "er", "es", "em")]
        return out
    if language in _FIRST:
        if n <= 10:
            return _choices(_FIRST[language][n - 1])
        if language == "it":
            stem = re.sub(r"[aeio]$", "", " ".join(words[0]))
            return [stem + e for e in ("esimo", "esima")]
        if language == "pt" and n < 40:
            tens = {1: "décim(o|a)", 2: "vigésim(o|a)", 3: "trigésim(o|a)"}[n // 10]
            return _choices(tens + (" " + _FIRST["pt"][n % 10 - 1] if n % 10 else ""))[:4]
        return []
    if language == "ru":
        low = next((k for k in (n % 100 if 9 < n % 100 < 20 else 0, n % 10, n % 100, n % 1000, n % 10000) if k), 0)
        if not low:
            return []
        head = [count(n - low, "ru")[0]] if n > low else [""]
        hint = hint.lower()
        if low == 3:
            stem, ends = "трет", {"м": "ьем ьим", "го": "ьего", "му": "ьему", "й": "ий ьей", "е": "ье ьи", "я": "ья", "ю": "ью", "х": "ьих"}
        else:
            stem = _RU.get(low) or count(low, "ru")[0].rstrip("ь")
            ends = {"м": "ом ым", "го": "ого", "му": "ому", "й": "ый ой", "е": "ое ые", "я": "ая", "ю": "ую", "х": "ых"}
        by_word = {"году": "м", "года": "го", "год": "й", "веке": "м", "века": "го", "век": "й", "веков": "х", "годов": "х", "годы": "е", "годах": "х", "гг": "е", "место": "е", "месте": "м"}
        if hint in SAY["ru"]["month"].split():
            order = ["го", "е"]
        else:
            key = by_word.get(hint) or next((k for k in sorted(ends, key=len, reverse=True) if hint.endswith(k) and len(hint) < 4), None)
            order = [key] if key else ["м", "го", "й", "е"]
        return [f"{h} {stem}{e}".strip() for h in head for k in order for e in ends[k].split()]
    if language == "cs" and n < 100:
        parts = [k for k in ([n] if n < 11 else [n // 10 * 10, n % 10] if n > 19 else []) if k]
        if not parts:
            return [count(n, "cs")[0] + e for e in ("ého", "ém", "ý", "á", "é")]
        soft = lambda k, e: {"ého": "ího", "ém": "ím", "ý": "í", "á": "í", "é": "í"}[e] if k in (1, 3) else e
        return [" ".join(_CS[k] + soft(k, e) for k in parts) for e in ("ého", "ém", "ý", "á", "é")]
    return []


def _roman(text: str) -> int:
    value = dict(zip("IVXLCDM", (1, 5, 10, 50, 100, 500, 1000)))
    n = [value[c] for c in text]
    return sum(-a if any(b > a for b in n[i + 1 : i + 2]) else a for i, a in enumerate(n))


def _spelled(text: str, language: str) -> list[str]:
    """The names of the letters, one after another."""
    names = SAY[language]["letters"]
    glue = "" if language == "ko" else " "
    if not names or any(c not in names for c in text.lower()):
        return []
    each = [_ways(names[c]) for c in text.lower()]
    return [glue.join(e[min(k, len(e) - 1)] for e in each) for k in range(max(map(len, each)))]


def _price(sign: str, text: str, language: str) -> list[list[str]]:
    say = SAY[language]
    money, plain = _ways(say["money"][sign]), _number(text, language)
    m = re.fullmatch(r"(\d+(?:[.,]\d{3})*)[.,](\d\d)", text)
    if m:  # five ninety-nine; five dollars and ninety-nine cents
        whole, small = list(count(int(re.sub(r"\D", "", m[1])), language, 2)), list(count(int(m[2]), language, 2))
        cents = ["pence", "p"] if (language, sign) == ("en", "£") else _ways(say["cent"])[:1]
        full = _mix([whole, money[:1], [""] + _ways(say["and_"]), small, cents + [""]], most=8)
        if not int(re.sub(r"\D", "", m[1])):  # $0.99
            full = _mix([small, cents], most=4) + full
        return [_mix([full + _mix([plain[:4], money[:1]]) + _mix([whole, small])])]
    return [plain, money + [""]]


def _stands_in(sign: str, word: str) -> bool:
    """Whether the money sign is in the token; one made of letters (RM, Kč) not as part of a longer word."""
    return bool(re.search(rf"(?<![^\W\d_]){sign}(?![^\W\d_])", word)) if sign.isalpha() else sign in word


def _in_capitals(words: Sequence[str]) -> set[int]:
    """Words of a passage written in capitals (four words in a row, or all of a text of two or more), which are not initials."""
    upper = [any(c.isalpha() for c in w) and w.upper() == w and w.lower() != w for w in words]
    out: set[int] = set()
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and (upper[j] or j > i and not any(c.isalpha() for c in words[j])):
            j += 1
        if j - i > 3 or i == 0 and j == len(words) > 1:
            out |= set(range(i, j))
        i = max(j, i + 1)
    return out


ELIDING = ("fr", "it", "ca")  # a short word joins the next one: l'URSS
_SOFT = {("fr", "c"): "/s/", ("it", "c"): "/tʃ/"}  # c' alone would be read as a k
DOTTED_DATES = ("de", "nb", "da", "sv", "fi", "cs", "pl", "ru", "uk", "bg", "tr", "ro", "hu")  # 24.12. is a day in these
_RATHER = 5  # a way written this many times stands that many places ahead of the next one


def _shouted(core: str, language: str, after: str) -> list[list[str]] | None:
    """A short word of a passage in capitals: read as a word, or it was in capitals before (SPD, XXI). The recording tells."""
    ordinal = re.fullmatch(r"([IVX]+)(?:E|[EÈ]ME)|(I)(?:ER|RE)", core) if language == "fr" else None  # XVIIIE, IER
    if ordinal and core not in ("IE", "VIE") and _ROMAN.fullmatch(ordinal[1] or ordinal[2]):  # "vie" is life far more often than sixth
        return [_ordinal(_roman(ordinal[1] or ordinal[2]), language) * _RATHER + [core.lower()]]
    if language in JOINED or not core.isalpha() or not (1 < len(core) < 6 or core in "VX" and language in ("es", "fr", "it", "pt")):
        return None
    word = [core.lower()] if len(core) > 1 else []
    spelled = [] if len(core) > 3 and _WORDLIKE.search(core) else _spelled(core, language)
    ways = word * _RATHER + spelled if _VOWELS.search(core) or not spelled else spelled
    if core.isascii() and _ROMAN.fullmatch(core) and _roman(core) < 100:
        n = _roman(core)
        ways = ways + list(count(n, language, 3)) + _ordinal(n, language, after.strip(".,"))
    return [ways] if set(ways) != set(word) else None


_DOT = {  # of an address, where the point in a number has another name
    "en": "dot", "de": "punkt", "fr": "point", "es": "punto", "it": "punto", "pt": "ponto", "nl": "punt", "sv": "punkt", "nb": "punktum", "da": "punktum", "fi": "piste",
    "pl": "kropka", "cs": "tečka", "ru": "точка", "uk": "крапка", "bg": "точка", "el": "τελεία", "hu": "pont", "ro": "punct", "ca": "punt", "gl": "punto", "tr": "nokta", "id": "titik", "ms": "titik", "vi": "chấm",
}  # fmt: skip


def _address(core: str, language: str) -> list[list[str]] | None:
    """www.example.org, example.com: with the dots said or left out."""
    if not re.fullmatch(r"(?:www\.)?\w[\w-]*(?:\.\w[\w-]*)*\.[a-z]{2,}", core) or not re.search(r"^www\.|\.(?:com|org|net|edu|gov|info)$", core):
        return None
    out: list[list[str]] = []
    for part in core.split("."):
        if out:
            out.append(_ways(_DOT.get(language) or SAY[language]["point"]) + [""])
        out.append(_spelled(part, language) + [part] if part == "www" or len(part) == 2 else [part])
    return out


def _token(token: str, language: str, before: str, after: str, loud: bool = False) -> list[list[str]] | None:
    """The parts of one token, or None when the language's reader should read it as it stands."""
    say = SAY[language]
    power = re.fullmatch(r"\W*(\d+(?:[.,]\d+)*)([²³])\W*", token)
    if power:  # 10²
        return [_number(power[1], language), _ways(_TO_THE[language]["²³".index(power[2])]) if language in _TO_THE else [""]]
    part = re.fullmatch(r"\W*(\d*)([¼½¾⅐-⅞])\W*", token)
    if part:  # 2½
        a, b = map(int, unicodedata.normalize("NFKC", part[2]).split("⁄"))
        fraction = _fraction(a, b, language)
        if fraction and part[1]:
            return [list(count(int(part[1]), language, 3)), _ways(say["and_"]) + [""], fraction[::-1] if language == "en" else fraction]
        return [fraction] if fraction else None
    text = token.translate(_POWERS)
    phone = re.fullmatch(r"\W*(0\d{1,3})-(\d{3,4})(?:-(\d{4}))?\W*", text)
    if phone and language in ("en", *JOINED):  # 010-1234-5678
        said = [_digits(p, language) for p in phone.groups() if p]
        return [_mix(said, "")] if language in JOINED else said
    if language in JOINED:
        text = re.sub(r"(?<=[A-Za-z])(?=[^\W\d_a-zA-Z])", "\u200b", text)
    low = text.strip("()[]«»„“”\"'’!?;:,…").lower()
    if low.rstrip(".") in say["short"] or low in say["short"]:
        key = low if low in say["short"] else low.rstrip(".")
        dotted = text.rstrip(",;:)").endswith(".") or "." in key or not key.isalnum() or text.isupper() and len(key) > 1 or language == "en" and key in ("mr", "mrs", "dr", "vs", "st", "mt", "ft") or key in ("jr", "sr", "nº") or key in _UNDOTTED.get(language, "").split() and text.lstrip("(\"'«“")[:1].isupper()
        if dotted and not (key == "no" and not re.match(r"\W*\d", after)):
            return [_ways(say["short"][key]) + ([key] if key.isalpha() and len(key) > 1 else [])]
    if len(low) > 2 and text.rstrip(",;:)").endswith(".") and re.search(r"^\W*\d|\d\W*$", after if re.match(r"\W*\d", after) else before):  # Dec. 24, 3 janv.
        stem = low.rstrip(".")
        months = [m for m in say["month"].split() if m.startswith(stem) and len(m) > max(len(stem), 4 * (len(stem) < 4))]
        if len(stem) > 2 and months:
            return [months]
    pieces = [(m.lastgroup, m.group()) for m in _PIECE.finditer(text)]
    after_number = bool(re.search(r"\d\W*$", before.translate(_POWERS)))
    dotted = re.fullmatch(r"(?:[^\W\d_]\.){2,}[^\W\d_]?", text.strip("()[],;:'\"’"))  # U.S., J.K.
    core = re.sub(r"^[^\w%s]+|[^\w%s]+$" % ((re.escape(SPOKEN),) * 2), "", text)
    after_number = after_number or bool(_SCALE.match(before.lower()))
    if after_number and core.isalpha() and core in say["money"]:  # 500 Kč
        return [_ways(say["money"][core])]
    if (after_number or re.search(r".[23]$", core)) and core.lower() in say["unit"]:
        return [_ways(say["unit"][core.lower()])]
    a, slash, b = core.partition("/")
    if slash and b.lower() in say["unit"]:
        if a.lower() in say["unit"] and (after_number or len(core) > 3):  # km/h
            return [_ways(say["unit"][a.lower()]), _ways(say["per"]), _ways(say["unit"][b.lower()])]
        if len(b) < 3 <= len(a) and a.isalpha() and (len(a) > 3 or a.islower()):  # miles/h
            return [[a], _ways(say["per"]), _ways(say["unit"][b.lower()])]
    short = re.fullmatch(r"([^\W\d_]{1,6}['’])([^\W\d_]{2,5})", core) if language in ELIDING else None
    if short and short[2].isupper() and (not loud or short[1].isupper()):  # l'URSS, dell'FBI
        name = _shouted(short[2], language, after) if loud else _token(short[2], language, "", after)
        if name and len(name) == 1:  # C'EST is a word more often than an É, an S and a T after a c'
            word, whole = short[2].lower(), core.lower()
            lead = _SOFT.get((language, short[1][:-1].lower()), short[1].lower())
            ways = [whole if way == word else f"{lead} {way}" for way in name[0]]
            if whole not in ways and _VOWELS.search(short[2]):
                ways.insert(0 if _WORDLIKE.search(short[2]) else len(ways), whole)
            return [ways]
        if name:
            return [[short[1].lower()], *name]
    if loud and not dotted and not any(c.isdigit() or c in SPOKEN for c in text):
        return _shouted(re.sub(r"^\W+|\W+$", "", text), language, after)
    if not any(k == "num" for k, _ in pieces):
        if after_number and re.fullmatch(r"°?[CF]", core) and "°" + core[-1] in say["sign"]:
            return [_ways(say["sign"]["°" + core[-1]])]
        if [k for k, _ in pieces] == ["sign"] and core:
            for table in ("sign", "money"):
                if core in say[table]:
                    return [_ways(say[table][core])]
            if core in "+&#":
                return [_ways(say[{"+": "plus", "&": "and_", "#": "number"}[core]])]
        if core.isascii() and _ROMAN.fullmatch(core) and (len(core) > 1 or language in ("es", "fr", "it", "pt") and core in "VX"):
            n = _roman(core)
            ways = _ordinal(n, language, after.strip(".,")) + list(count(n, language, 6))
            if n > 10 and language in ("es", "pt"):  # siglo doce, século doze
                ways = list(count(n, language, 6)) + _ordinal(n, language, after.strip(".,"))
            if language == "en":
                ways = list(count(n, language, 2)) + ["the " + o for o in _ordinal(n, language)] + _ordinal(n, language)
            return [ways + _spelled(core, language) + ([core.lower()] if any(c in core for c in "IV") and len(core) > 1 and n not in (2, 3) else [])]
        m = re.fullmatch(r"([IVX]+)(er|re|e|è?me)", core) if language == "fr" else None
        if m and _ROMAN.fullmatch(m[1]):
            return [_ordinal(_roman(m[1]), "fr")]
        if language in ("zh", "yue") and core.isascii() and core.isupper() and len(core) < 6:
            return [_spelled(re.sub(r"[\W_]", "", core), language)]
        if (dotted or core.isupper() and 2 <= len(core) <= 5 and core.isalpha()) and language not in JOINED:
            letters = core.replace(".", "")
            spelled = _spelled(letters, language)
            if spelled:
                if dotted or not _WORDLIKE.search(letters):  # FBI, and AND or END in capitals for weight: the recording tells
                    return [spelled + ([letters.lower()] if not dotted and _VOWELS.search(letters) else [])]
                return [[letters.lower()] + spelled if len(letters) > 3 else spelled + [letters.lower()]]
        address = _address(core, language)
        if address:
            return address
        parts = [w for k, w in pieces if k == "word"]
        if not loud and len(parts) > 1 and language not in JOINED and any(w.isupper() and len(w) < 6 for w in parts) and all(k in ("word", "dash", "slash") for k, _ in pieces):  # US-Dollar, CDU/CSU
            return [((_spelled(w, language) if len(w) == 1 else (_token(w, language, "", "") or [[]])[0]) or [w.lower()]) if w.isupper() else [w.lower()] for w in parts]
        if len(parts) > 1 and language not in JOINED and [k for k, _ in pieces] == ["word", "sign", "word"] and pieces[1][1] == "&":  # Q&A, AT&T
            one = lambda w: (_spelled(w, language) if w.isupper() and len(w) < 4 else []) + [w.lower()]
            return [one(parts[0]), _ways(say["and_"]), one(parts[1])]
        return None

    out: list[list[str]] = []
    i, money = 0, None
    while i < len(pieces):
        kind, piece = pieces[i]
        last = pieces[i - 1] if i else ("", "")
        nxt = pieces[i + 1] if i + 1 < len(pieces) else ("", "")
        i += 1
        if kind == "sign" and piece == "%" and nxt[0] == "num" and language in _PERCENT:  # Turkish writes %50
            i += 1
            out.append([_PERCENT[language].replace("<", w) for w in _number(nxt[1], language)])
        elif kind == "num":
            ends = text.rstrip(")]\"'»“”,;:").endswith(piece + ".") and not nxt[0]
            n = int(piece) if piece.isdigit() and len(piece) < 7 else None
            if money:
                scale = _ways(_MILLION[language] if nxt[1] in ("m", "M") and language in _MILLION else say["unit"].get(nxt[1].lower(), nxt[1].lower())) if nxt[0] == "word" else [""]
                if _SCALE.match(scale[0]):  # $3.55bn
                    i += 1
                    out += [_number(piece, language), scale, _ways(say["money"][money]) + [""]]
                elif _SCALE.match(after.lower()):  # $3.55 billion
                    out += [_number(piece, language), _ways(say["money"][money]) + [""]]
                else:
                    out += _price(money, piece, language)
                money = None
                continue
            near = [w.strip(".,;:()").lower() for w in (before, after)]
            dated = any(w and w in say["month"].split() for w in near)
            date = re.fullmatch(r"(\d{1,2})[./](\d{1,2})[./](\d{4}|\d\d)", re.sub(r"[-–]", "/", re.sub(r"[^\d./–-]", "", text)))
            if date and say["month"]:
                a, b, year = int(date[1]), int(date[2]), date[3]
                months = say["month"].split()
                forms = []
                for day, month in ((a, b), (b, a)):
                    if 0 < month < 13 and 0 < day < 32:
                        d = _ordinal(day, language, months[month - 1])[:2] + list(count(day, language, 2))
                        forms += _mix([[months[month - 1]], d], most=3) if language == "en" else _mix([d, ["de"] if language in ("es", "pt") else [""], [months[month - 1]]], most=3)
                forms += _mix([list(count(a, language, 1)), list(count(b, language, 1))])
                return [forms, _whole(year, language)]
            date = re.fullmatch(r"\W*(\d{1,2})\.(\d{1,2})\.\W*", text)
            if date and say["month"] and language in DOTTED_DATES and 0 < int(date[1]) < 32 and 0 < int(date[2]) < 13:  # am 24.12.
                a, b = int(date[1]), int(date[2])
                day, month = _ordinal(a, language)[:2] + list(count(a, language, 2)), [say["month"].split()[b - 1], *_ordinal(b, language)[:2], *count(b, language, 2)]
                return [_mix([day, month], most=8) + _number(f"{a}.{b}", language)[:4]]  # or figure 1.1 at the end of a sentence
            if nxt[0] == "dash" and i + 1 < len(pieces) and pieces[i + 1][0] == "word" and _suffix(pieces[i + 1][1], language):
                i += 1
                nxt = pieces[i]  # 3-й, 1970-talet
            ordinal = nxt[0] == "word" and _suffix(nxt[1], language)
            if n is not None and ordinal:
                i += 1
                ways = _ordinal(n, language, nxt[1])
                if nxt[1] == "ª":
                    ways.sort(key=lambda w: not w.endswith("a"))
                if ordinal == "plural":  # 1990s, 1980er, 80-х
                    ways = _decades(n, language)
                out.append(ways + list(count(n, language)))
                continue
            if nxt[0] == "sign" and nxt[1] in "º°" and n and language in _FIRST and pieces[i + 1 : i + 2] == []:
                i += 1
                out.append(_ordinal(n, language) + [f"{c} {d}" for c in count(n, language, 3) for d in _ways(say["sign"]["°"])] + list(count(n, language, 3)))
                continue
            ways = _number(piece, language)
            if language == "en" and i == 1 and re.match(r"\W*\.\d", text):  # .5
                out.append(["point", "zero point", "oh point"])
            if n is not None and language == "ko" and piece[0] != "0":
                if nxt[1][:1] == "월" and n in (6, 10):
                    ways = ["유" if n == 6 else "시"] + ways
                ways = (_native(n) + ways) if n < 20 and not re.match("년|월|일|차|층|위|점|분|세기|퍼|킬|만|억|천|백|,", nxt[1]) else ways + _native(n)
            if n is not None and language == "ru" and len(piece) == 4 and 1000 <= n < 2100 or n is not None and language == "ru" and (dated or near[1] in ("веке", "века", "век")):
                ways = _ordinal(n, language, near[1]) + ways
            elif n is not None and dated and len(piece) < 3:
                o = _ordinal(n, language)
                ways = {"en": o + ways + ["the " + w for w in o], "de": o + ways}.get(language, ways + o)
            elif n is not None and ends and language in ("de", "cs"):
                ways = ways + _ordinal(n, language) if len(piece) == 4 or not after else _ordinal(n, language) + ways
            elif n is not None and language == "ru" and n < 100:
                ways = ways + _ordinal(n, language, near[1])[:2]
            if nxt == ("sign", "%") and language in _PERCENT:
                i += 1
                out.append([_PERCENT[language].replace("<", w) for w in ways])
                continue
            if nxt[0] == "slash" and i + 1 < len(pieces) and pieces[i + 1][0] == "num" and pieces[i + 1][1].isdigit() and n is not None:
                m = int(pieces[i + 1][1])
                i += 2
                plain = _mix([ways[:3], ["", *_ways(say["per"])[:1]], list(count(m, language, 3))], most=8)
                out.append(_fraction(n, m, language) + plain if n < m < 11 or language in JOINED else plain + _fraction(n, m, language))
                continue
            if nxt[0] == "sign" and nxt[1] == "°" and i + 1 < len(pieces) and pieces[i + 1][1] in ("C", "F", "С"):
                i += 2
                out += [ways, _ways(say["sign"].get("°" + pieces[i - 1][1].replace("С", "C"), say["sign"].get("°", "")))]
                continue
            out.append(ways)
        elif kind == "sign":
            if piece in say["money"]:
                if nxt[0] == "num":
                    money = piece
                else:
                    out.append(_ways(say["money"][piece]))
            elif piece in say["sign"]:
                ways = _ways(say["sign"][piece])
                out.append(ways)
            elif piece in "+#&=":
                key = {"+": "plus", "#": "number", "&": "and_"}.get(piece)
                if key:
                    out.append(_ways(say[key]) + ([""] if piece == "+" else []))
        elif kind == "dash":
            if last[0] == "num" and nxt[0] == "num":
                out.append(_ways(say["to"]))
            elif not last[0] and nxt[0] == "num":
                out.append(_ways(say["minus"]))
        elif kind == "slash":
            if last[0] in ("word", "num") and nxt[0] == "word":  # km/h, $20/hour
                out.append(_ways(say["per"]))
        else:
            after_amount = last[0] in ("num", "slash") or last[0] == "dash" and len(pieces) > 2
            key = piece.lower()
            full = key + nxt[1] if nxt == ("num", "2") or nxt == ("num", "3") else key
            if piece in say["money"]:  # Rp5.000, 500Kč
                if nxt[0] == "num":
                    money = piece
                else:
                    out.append(_ways(say["money"][piece]))
            elif len(pieces) > i + 1 and nxt[0] == "slash" and f"{key}/{pieces[i + 1][1].lower()}" in say["unit"]:
                i += 2
                out.append(_ways(say["unit"][f"{key}/{pieces[i - 1][1].lower()}"]))
            elif after_amount and full in say["unit"] and full != key:
                i += 1
                out.append(_ways(say["unit"][full]))
            elif after_amount and key in say["unit"]:
                out.append(_ways(say["unit"][key]) + (_spelled(key, language) if len(key) < 3 else []))
            elif piece.isupper() and piece.isascii() and len(piece) <= 5 or len(piece) == 1:
                if nxt == ("sign", "$") and i + 1 < len(pieces) and (piece == "US" or piece + "$" in say["money"]):  # US$5, R$5
                    i += 1
                    money = piece + "$" if piece + "$" in say["money"] else "$"
                    continue
                spelled, word = _spelled(piece, language), [key] if _WORDLIKE.search(piece.upper()) else []
                out.append((word + spelled if len(piece) > 3 else spelled + word) or [key])
            else:
                out.append([piece])
    if language in JOINED:
        return [_mix(out, "")]
    return [[w.strip() for w in p] for p in out]


def _suffix(word: str, language: str) -> str:
    """What letters written against a number make of it: an ordinal, a plural, or nothing special."""
    w = word.lower().strip("'’")
    endings = {"en": "st nd rd th", "fr": "er re ère e è ème eme nd nde", "nl": "e de ste", "sv": "a e", "ru": "м го й е я ю х му ый ой ого ом ая ое ые ых ти и", "es": "o a er ro ra º ª", "pt": "o a º ª", "it": "o a º ª", "de": "te ten ter", "cs": ""}
    if (language, w) in {("en", "s"), ("de", "er"), ("ru", "х"), ("ru", "е"), ("sv", "talet"), ("nl", "er")} and word != "E":
        return "plural"
    return "ordinal" if w in endings.get(language, "").split() else ""


def _decades(n: int, language: str) -> list[str]:
    ways = _whole(str(n), language) + (list(count(n % 100, language)) if n > 99 and n % 100 else [])
    if language == "en":
        return [w[:-1] + "ies" if w.endswith("y") else w + "s" for w in ways]
    if language == "de":
        return [w + "er" for w in ways]
    if language == "sv":
        return [w + " talet" for w in ways]
    if language == "ru":
        return _ordinal(n, "ru", "х") + (_ordinal(n % 100, "ru", "х") if n > 99 and n % 100 else []) + _ordinal(n, "ru", "е")
    return ways


_PARTS = {  # the parts of a whole that are not called by the ordinal: one, several
    "en": {2: "half halves"},
    "es": {2: "medio medios", 3: "tercio tercios"},
    "fr": {2: "demi demis", 3: "tiers tiers", 4: "quart quarts"},
    "it": {2: "mezzo mezzi"},
    "pt": {2: "meio meios", 3: "terço terços"},
}


def _fraction(a: int, b: int, language: str) -> list[str]:
    half = {"en": "one half|a half|half", "es": "un medio|medio", "fr": "un demi", "de": "ein halb|einhalb", "it": "un mezzo|mezzo", "pt": "meio|um meio", "ru": "одна вторая|половина"}
    if (a, b) == (1, 2) and language in half:
        return _ways(half[language])
    if language == "ko":
        return [count(b, "ko")[0] + "분의" + count(a, "ko")[0]]
    if language in ("zh", "yue"):
        return [count(b, language)[0] + "分之" + count(a, language)[0]]
    o = _ordinal(b, language, "я")
    if b in _PARTS.get(language, {}):
        return _mix([list(count(a, language)), [_PARTS[language][b].split()[a > 1]]], most=6)
    if language == "en":
        quarter = [("one quarter" if a == 1 else count(a, "en")[0] + " quarters")] if b == 4 else []
        return quarter + [f"{count(a, 'en')[0]} {w}{'s' if a > 1 else ''}" for w in o]
    if language == "de":
        return [f"{'ein' if a == 1 else count(a, 'de')[0]} {w[:-2]}el" for w in o[:1]]
    if language == "it":
        return _mix([list(count(a, language)), [w if a == 1 else re.sub(r"o$", "i", w) for w in o[:1]]], most=6)
    if language in ("es", "pt", "fr"):
        return _mix([list(count(a, language)), [w if a == 1 else w + "s" for w in o]], most=6)
    if language == "ru":
        return [f"одна {o[0]}"] if a == 1 and o else []
    return []


def readings(words: Sequence[str], language: str) -> dict[int, list[list[str]]]:
    """Index of a token -> its parts, each a list of ways to say it in the language's own words, likeliest first.

    Only tokens the language's own reader cannot take as they stand are listed. A way may be "" (the
    part is often left unsaid); "/a.b/" gives sounds instead of words.
    """
    code = language.split("-")[0].lower()
    if code not in SAY:
        return {}
    words = [unicodedata.normalize("NFC", str(w)) for w in words]
    if code in JOINED:
        words = [unicodedata.normalize("NFKC", w) if re.search("[０-９％]", w) else w for w in words]
    out: dict[int, list[list[str]]] = {}
    say, k = SAY[code], 0
    loud = _in_capitals(words)
    at = lambda j: words[j] if 0 <= j < len(words) else ""
    while k < len(words):
        # 5 000 000: one number written as several tokens
        j = k + 1
        if re.fullmatch(r"\W*\d{1,3}", at(k)) and not re.fullmatch(r"\W*0+", at(k)):
            while re.fullmatch(r"\d{3}", at(j)):
                j += 1
            if re.fullmatch(r"\d{3}(?:[.,]\d+)?\W*", at(j)):
                j += 1
        if j > k + 1:
            decimals = re.search(r"\d{3}[.,](\d+)", at(j - 1))  # 1 234,56
            groups = [int(re.sub(r"\D", "", re.sub(r"(?<=\d)[.,]\d+", "", w))) for w in words[k:j]]
            for g, group in enumerate(groups):
                power = 1000 ** (len(groups) - 1 - g)
                if group:
                    ways = list(count(group * power, code))
                    if g + 1 < len(groups) and groups[g + 1] == 0:  # the word for the power goes to the zeros
                        cut = [w.rsplit(" ", 1) if " " in w else (w[: max(1, len(w) // 2)], w[max(1, len(w) // 2) :]) if code in JOINED else (w, "") for w in ways]
                        out[k + g], out[k + g + 1] = [list(dict.fromkeys(a for a, _ in cut))], [list(dict.fromkeys(b for _, b in cut))]
                    else:
                        out[k + g] = [ways]
                elif k + g not in out:
                    out[k + g] = [[""]]
            if decimals:
                out[j - 1] += [_ways(say["point"]) + [""], _digits(decimals[1], code) + (list(count(int(decimals[1]), code, 4)) if len(decimals[1]) < 4 and decimals[1][0] != "0" else [])]
            tail = re.search(r"[%€$]$", at(j - 1).rstrip(".,;:)"))
            signs = {**say["money"], **say["sign"]}
            if tail and tail[0] in signs:
                out[j - 1].append(_ways(signs[tail[0]]))
            k = j
            continue
        dotted = tuple(at(i).lower().strip("(),;:").rstrip(".") for i in (k, k + 1))
        if at(k).rstrip(",").endswith(".") and dotted in _PAIRS.get(code, {}):
            out[k], out[k + 1] = ([[t]] for t in _PAIRS[code][dotted])
            k += 2
            continue
        clock = re.fullmatch(r"\W*(\d\d?)[:.]([0-5]\d)", at(k))
        if clock and dotted[1] in ("uhr", "uur", "h", "ч") and int(clock[1]) < 25:  # 8:46 Uhr: acht | Uhr sechsundvierzig
            hour = _ways(say["unit"].get(dotted[1], dotted[1]))
            out[k], out[k + 1] = [list(count(int(clock[1]), code, 3))], [hour, list(count(int(clock[2]), code, 3)) if int(clock[2]) else [""]]
            k += 2
            continue
        if at(k).strip(",.") == "00" and code == "fr" and at(k - 1).lower() == "h":
            out[k] = [["", "zéro zéro"]]
            k += 1
            continue
        halves = re.fullmatch(r"[(\"'«“„]*((\d+)[.,](\d\d))", at(k)) if code not in ("en", *JOINED) else None
        if halves and int(halves[3]) and (dotted[1] in say["unit"] or at(k + 1).strip(".,;)") in say["money"]):  # 3,50 m: trois | mètres cinquante
            unit = say["unit"].get(dotted[1]) or say["money"][at(k + 1).strip(".,;)")]
            out[k] = [_number(halves[1], code) + list(count(int(halves[2]), code, 3))]
            out[k + 1] = [_ways(unit), ["", *count(int(halves[3]), code, 2)]]
            k += 2
            continue
        sign = next((c for c in sorted(say["money"], key=len, reverse=True) if _stands_in(c, words[k])), None)
        if sign and not re.search(r"\d", words[k]) and re.fullmatch(r"\d+(?:[.,]\d+)*", at(k + 1)) and _SCALE.match(at(k + 2).lower()) and code not in JOINED:  # R$ 5 milhões: cinco | milhões | de reais
            money = _ways(say["money"][sign])
            of = _OF.get(code, "")
            out[k], out[k + 1] = [_number(at(k + 1), code)], [[re.sub(r"^\W+|\W+$", "", at(k + 2))]]
            out[k + 2] = [[of + w for w in money] + [""] + (money if of else [])]
            k += 3
            continue
        behind = sign and re.search(r"\d\W*$", at(k - 1)) and (sign[-1] in "€₽₺" and code != "en" or sign.isalpha() and sign not in ("RM", "Rp", "Rs"))  # 100 kr 3 dagar
        cents = re.fullmatch(r"\W*(\d+)[.,](\d\d)\W*", at(k + 1)) if sign and not re.search(r"\d", words[k]) and not behind and code not in JOINED else None
        if cents and int(cents[2]):  # R$ 3,50: três | reais e cinquenta
            small = list(count(int(cents[2]), code, 2))
            out[k] = [list(count(int(cents[1]), code, 3)) + _number(f"{cents[1]}{'.' if code in POINT else ','}{cents[2]}", code)[:4]]
            out[k + 1] = [_ways(say["money"][sign])[:2], small + _mix([[w for w in _ways(say["and_"]) if w][:1] or [""], small]) + _mix([small, _ways(say["cent"])[:1]] if say.get("cent") else [small]) + [""]]
            k += 2
            continue
        if sign and not behind and not re.search(r"\d", words[k]) and re.match(r"\W*\d", at(k + 1)):  # US$ 30: thirty | dollars
            out[k], out[k + 1] = _token(at(k + 1), code, "", at(k + 2)) or [[""]], [_ways(say["money"][sign])]
            k += 2
            continue
        note = NOTE.search(words[k])
        if note and (note[0][0] == "[" or words[k][: note.start()].strip("([\"'“„«").rstrip(".,;:!?)\"'”“»").lower() not in say["unit"]):
            word = words[k][: note.start()]
            number = [w for d in re.findall(r"\d+", unicodedata.normalize("NFKC", note[0])) for w in count(int(d), code, 1)]
            out[k] = (_token(word, code, at(k - 1), at(k + 1), k in loud) or [[re.sub(r"^\W+|\W+$", "", word)]]) + [["", " ".join(number)]]
            k += 1
            continue
        parts = _token(words[k], code, at(k - 1), at(k + 1), k in loud)
        if parts:
            if sign and re.search(r"\d", words[k]) and _SCALE.match(at(k + 1).lower()):  # $5 million: five | million dollars
                out[k] = parts[:-1] or parts
                of = _OF.get(code, "")
                out[k + 1] = [[re.sub(r"^\W+|\W+$", "", at(k + 1))], [of + w for w in _ways(say["money"][sign])] + [""] + (_ways(say["money"][sign]) if of else [])]
                k += 2
                continue
            out[k] = parts
        k += 1
    if code in JOINED:
        out = {i: [[w.replace(" ", "") for w in _mix(p, "")]] for i, p in out.items()}
    return out

"""Readers for languages whose spelling gives the sounds almost letter by letter.

One small table per language, read by one routine. A table is a string of entries
`letters=sounds`: the longest entry that fits is taken, sounds are separated by dots, and
nothing after the `=` means the letters are silent. An entry can ask for what comes next
(`c/ei=s`: c before e or i) and for the start of the word (`^st=ʃ.t`). In the part after the
slash `$` is the end of the word, `V` any vowel letter of the language and `C` anything else.
`C>` in front asks for a consonant letter just before (`C>я=a`: я after a consonant).
A letter with an accent the table does not list is read as the plain letter.

The scripts of India (one table for the family: a consonant carries a vowel unless a sign says
otherwise), Ethiopic (each character is a consonant and a vowel), Lao, Burmese and Khmer have
routines of their own. The languages written in Cyrillic share a base table.

These tables are broad: one sound per letter group, no stress, no vowel reduction. That is
enough to line words up with audio, which is all the aligner asks of them.
"""

from __future__ import annotations

import functools
import itertools
import re
import unicodedata

_LATIN = "a=a b=b c=k d=d e=e f=f g=g h=h i=i j=j k=k l=l m=m n=n o=o p=p q=k r=r s=s t=t u=u v=v w=w x=k.s y=j z=z"
_SLAVIC = "c=ts č=tʃ š=ʃ ž=ʒ j=j h=x w=v x=k.s y=i q=k"
_BANTU = "ch=tʃ sh=ʃ ny=ɲ ng'=ŋ ng=ŋ.g j=dʒ y=j c=tʃ"
_IBERIAN = "ch=tʃ ll=ʎ ñ=ɲ c/eiéí=s qu/eiéí=k qu=k.w gu/eiéí=g gü=g.w h= v=b y=ʝ rr=r z=s x=k.s j=x g/eiéí=x"

# code: (vowel letters, tables in the order they apply, later ones override)
_TABLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "de": ("aeiouyäöü", (_LATIN, "tsch=tʃ sch=ʃ chs=k.s chst=x.s.t sechst=z.ɛ.k.s.t wachst=v.a.k.s.t wächst=v.ɛ.k.s.t wechst=v.ɛ.k.s.t ^geh/aouäöü=g.ə.h ^gehi=g.ə.h.i ^gehei=g.ə.h.aɪ ^gehem=g.ə.h.e.m ^gehetz=g.ə.h.e.ts ^beh/V=b.ə.h ^unge=ʊ.n.g.ə "
                         "^ange/bfghkmpstuwz=a.n.g.ə ^angeno=a.n.g.ə.n.o ^angene=a.n.g.ə.n.e ^angeleg=a.n.g.ə.l.e.g ^angelei=a.n.g.ə.l.aɪ ^angest=a.n.g.ə.ʃ.t ^angesp=a.n.g.ə.ʃ.p ^einge=aɪ.n.g.ə ^eingehen=aɪ.n.g.eː.ə.n ^eingeht=aɪ.n.g.eː.t ^eingehst=aɪ.n.g.eː.s.t ^angehen=a.n.g.eː.ə.n ^angeht=a.n.g.eː.t ^angehst=a.n.g.eː.s.t ch=x ck=k ph=f qu=k.v ^sp=ʃ.p ^st=ʃ.t ie=iː ei=aɪ ai=aɪ eu=ɔʏ äu=ɔʏ au=aʊ ä=ɛ ö=ø ü=y ß=s z=ts tz=ts v=f w=v s/V=z ss=s th=t dt=t ng=ŋ nk=ŋ.k "
                         "ah=aː eh=eː ih=iː oh=oː uh=uː äh=ɛː öh=øː üh=yː aa=aː ee=eː oo=oː b/$=p d/$=t g/$=k ig/$=ɪ.ç er/$=ɐ e/$=ə en/$=ə.n el/$=ə.l y=y pf=pf c=k tion=ts.i.o.n ien/$=i.ə.n ^familie/$=f.a.m.iː.l.i.ə ^linie/$=l.iː.n.i.ə ^serie/$=z.eː.r.i.ə ^studie/$=ʃ.t.uː.d.i.ə")),
    "nl": ("aeiouyĳ", (_LATIN, "ij=ɛi ĳ=ɛi ei=ɛi ui=œy ou=ʌu au=ʌu oe=u eu=ø ie=i aa=aː ee=eː oo=oː uu=y u=ʏ sch=s.x ch=x g=ɣ sj=ʃ tj=tʃ nj=ɲ ng=ŋ nk=ŋ.k w=ʋ c/eiy=s d/$=t b/$=p e/$=ə en/$=ə.n h=ɦ y=i x=k.s ^en/$=ɛ.n ^een/$=ə.n ^het/$=ə.t ^uh/$=ə ^uhm/$=ə.m ^t/$=ə.t ^n/$=ə.n ^k/$=k ^s/$=s ^m/$=m "
                         "tie/$=ts.i ties/$=ts.i.s stie/$=s.t.i lijk/$=l.ə.k lijke/$=l.ə.k.ə lijks/$=l.ə.k.s lijkse/$=l.ə.k.s.ə ^lijk/$=l.ɛi.k ^lijken/$=l.ɛi.k.ə.n ^gelijk=ɣ.ə.l.ɛi.k tegelijk=t.ə.ɣ.ə.l.ɛi.k ongelijk=ɔ.n.ɣ.ə.l.ɛi.k vergelijk=v.ə.r.ɣ.ə.l.ɛi.k th=t")),
    "af": ("aeiouyêëôû", (_LATIN, "g=x v=f w=v oe=u ie=i eu=øə ui=œy y=əi tj=c dj=c sj=ʃ ng=ŋ nk=ŋ.k aa=ɑː ee=eə oo=oə ou=œu ê=ɛː ë=ə e/$=ə ch=x c=k d/$=t b/$=p")),
    "sv": ("aeiouyåäö", (_LATIN, "skj=ɧ stj=ɧ sj=ɧ sch=ɧ ch=ɧ sk/eiyäö=ɧ tj=ɕ kj=ɕ k/eiyäö=ɕ g/eiyäö=j ng=ŋ nk=ŋ.k gn=ŋ.n å=o ä=ɛ ö=ø u=ʉ o=u y=y c/eiy=s ck=k z=s w=v rs=ʂ rt=ʈ rd=ɖ rn=ɳ rl=ɭ dj=j gj=j hj=j lj=j "
                         "^och/$=ɔ ^dem/$=d.ɔ.m ^det/$=d.e ^mig/$=m.ɛ.j ^dig/$=d.ɛ.j ^sig/$=s.ɛ.j")),
    "nb": ("aeiouyåæø", (_LATIN, "skj=ʃ sj=ʃ sk/iy=ʃ kj=ç k/iy=ç tj=ç g/iy=j gj=j hj=j hv=v lj=j rs=ʂ rt=ʈ rd=ɖ rn=ɳ rl=ɭ ng=ŋ nk=ŋ.k å=ɔ æ=æ ø=ø u=ʉ o=u y=y c/eiy=s ck=k z=s w=v "
                         "^og/$=ɔ ^det/$=d.e ^de/$=d.i ^meg/$=m.æ.i ^deg/$=d.æ.i ^seg/$=s.æ.i")),
    "fi": ("aeiouyäö", (_LATIN, "ä=æ ö=ø y=y a=ɑ ng=ŋ nk=ŋ.k c=k z=ts w=v")),
    "et": ("aeiouõäöü", (_LATIN, "õ=ɤ ä=æ ö=ø ü=y š=ʃ ž=ʒ c=ts w=v y=i")),
    "hu": ("aáeéiíoóöőuúüű", (_LATIN, "dzs=dʒ cs=tʃ dz=dz gy=ɟ ly=j ny=ɲ sz=s zs=ʒ ty=c s=ʃ c=ts a=ɒ á=aː e=ɛ é=eː í=iː ó=oː ö=ø ő=øː ú=uː ü=y ű=yː w=v y=i")),
    "pl": ("aąeęioóuy", (_LATIN, "dzi/V=dʑ dzi=dʑ.i ci/V=tɕ ci=tɕ.i si/V=ɕ si=ɕ.i zi/V=ʑ zi=ʑ.i ni/V=ɲ ni=ɲ.i ch=x cz=tʃ dz=dz dź=dʑ dż=dʒ rz=ʒ sz=ʃ ć=tɕ ś=ɕ ź=ʑ ż=ʒ ł=w ń=ɲ w=v c=ts ą=ɔ.n ę=ɛ.n ę/$=ɛ ó=u y=ɨ e=ɛ o=ɔ h=x "
                         "b/$=p d/$=t g/$=k w/$=f z/$=s ż/$=ʃ")),
    "cs": ("aáeéěiíoóuúůyý", (_LATIN, _SLAVIC, "ch=x ř=r ď=ɟ ť=c ň=ɲ dě=ɟ.ɛ tě=c.ɛ ně=ɲ.ɛ mě=m.ɲ.ɛ ě=j.ɛ di=ɟ.i ti=c.i ni=ɲ.i dí=ɟ.iː tí=c.iː ní=ɲ.iː e=ɛ é=ɛː á=aː í=iː ý=iː ó=oː ú=uː ů=uː ou=oʊ h=ɦ")),
    "sk": ("aáäeéiíoóôuúyý", (_LATIN, _SLAVIC, "ch=x dž=dʒ dz=dz ď=ɟ ť=c ň=ɲ ľ=ʎ ĺ=l ŕ=r ô=u.o ä=ɛ de=ɟ.ɛ te=c.ɛ ne=ɲ.ɛ di=ɟ.i ti=c.i ni=ɲ.i e=ɛ á=aː é=ɛː í=iː ý=iː ó=oː ú=uː h=ɦ")),
    "sl": ("aeiou", (_LATIN, _SLAVIC, "e=ɛ o=ɔ lj=l.j nj=n.j")),
    "hr": ("aeiou", (_LATIN, _SLAVIC, "dž=dʒ ć=tɕ đ=dʑ lj=ʎ nj=ɲ")),
    "lt": ("aąeęėiįyouųū", (_LATIN, _SLAVIC, "ch=x dž=dʒ dz=dz ą=aː ę=eː ė=eː į=iː ų=uː ū=uː y=iː e=ɛ o=oː h=ɣ")),
    "lv": ("aāeēiīouū", (_LATIN, _SLAVIC, "dž=dʒ dz=dz ģ=ɟ ķ=c ļ=ʎ ņ=ɲ ā=aː ē=eː ī=iː ū=uː o=u.o")),
    "ro": ("aăâeiîou", (_LATIN, "ă=ə â=ɨ î=ɨ ș=ʃ ş=ʃ ț=ts ţ=ts che=k.e chi=k.i ghe=g.e ghi=g.i c/ei=tʃ g/ei=dʒ j=ʒ y=i w=v")),
    "it": ("aeiouàèéìòù", (_LATIN, "gli/V=ʎ gli=ʎ.i gn=ɲ sci/aou=ʃ sc/ei=ʃ ci/aou=tʃ gi/aou=dʒ c/eièéì=tʃ g/eièéì=dʒ ch=k gh=g qu=k.w gu/V=g.w h= z=ts y=i w=v c'/eièéì=tʃ c’/eièéì=tʃ")),
    "pt": ("aáàâãeéêiíoóôõuú", (_LATIN, "ch=ʃ lh=ʎ nh=ɲ ç=s c/eiéêí=s qu/eiéêí=k qu=k.w gu/eiéêí=g g/eiéêí=ʒ j=ʒ x=ʃ ss=s rr=ʁ ^r=ʁ r=ɾ ão=ɐ̃.w ã=ɐ̃ õ=õ é=ɛ ó=ɔ ém/$=ẽ êm/$=ẽ am/$=ɐ̃.w em/$=ẽ o/$=u os/$=u.s e/$=i es/$=i.s te/$=tʃ.i de/$=dʒ.i ti=tʃ.i di=dʒ.i l/$=w h= z/$=s ou=o y=i w=v")),
    "ca": ("aàeèéiíïoòóuúü", (_LATIN, _IBERIAN, "l·l=l ny=ɲ ç=s c/eiéèí=s qu/eiéèí=k gu/eiéèí=g g/eiéèí=ʒ j=ʒ x=ʃ tx=tʃ ig/$=tʃ ss=s y=i z=z è=ɛ ò=ɔ")),
    "gl": ("aáeéiíoóuúü", (_LATIN, _IBERIAN, "x=ʃ nh=ŋ c/eiéí=θ z=θ g/eiéí=x j=ʃ")),
    "ast": ("aáeéiíoóuúü", (_LATIN, _IBERIAN, "x=ʃ c/eiéí=θ z=θ")),
    "tr": ("aeıioöuüâîû", (_LATIN, "c=dʒ ç=tʃ ş=ʃ ğ= ı=ɯ ö=ø ü=y j=ʒ y=j")),
    "az": ("aeəıioöuü", (_LATIN, "c=dʒ ç=tʃ ş=ʃ ğ=ɣ x=x q=g ı=ɯ ö=ø ü=y ə=æ j=ʒ y=j")),
    "uz": ("aeiou", (_LATIN, "ch=tʃ sh=ʃ ng=ŋ oʻ=o o'=o o‘=o gʻ=ɣ g'=ɣ g‘=ɣ ngʻ=n.ɣ ng'=n.ɣ ng‘=n.ɣ ʻ= ‘= o=ɒ x=χ q=q j=dʒ y=j ʼ= '= ’=")),
    "id": ("aeiou", (_LATIN, "ngg=ŋ.g ng=ŋ ny=ɲ sy=ʃ kh=x c=tʃ j=dʒ y=j e=ə é=e v=f")),
    "ms": ("aeiou", (_LATIN, "ngg=ŋ.g ng=ŋ ny=ɲ sy=ʃ kh=x gh=ɣ c=tʃ j=dʒ y=j e=ə é=e v=f")),
    "jv": ("aeiouèé", (_LATIN, "ngg=ŋ.g ng=ŋ ny=ɲ dh=ɖ th=ʈ c=tʃ j=dʒ y=j e=ə è=ɛ é=e")),
    "fil": ("aeiou", (_LATIN, "^ng/$=n.a.ŋ ^mga/$=m.a.ŋ.a ng=ŋ ts=tʃ dy=dʒ sy=ʃ ñ=ɲ y=j j=dʒ c/ei=s z=s v=b f=p")),
    "ceb": ("aeiou", (_LATIN, "^mga/$=m.a.ŋ.a ng=ŋ ts=tʃ dy=dʒ sy=ʃ ñ=ɲ y=j j=dʒ c/ei=s z=s v=b f=p e=i o=u")),
    "mi": ("aeiouāēīōū", (_LATIN, "wh=f ng=ŋ r=ɾ ā=aː ē=eː ī=iː ō=oː ū=uː")),
    "sw": ("aeiou", (_LATIN, _BANTU, "dh=ð th=θ gh=ɣ kh=x")),
    "sn": ("aeiou", (_LATIN, _BANTU, "zh=ʒ n'=ŋ bh=b dh=d ph=p th=t kh=k sv=s zv=z ts=ts dz=dz v=v")),
    "ny": ("aeiou", (_LATIN, _BANTU, "ŵ=w ph=p th=t kh=k ts=ts dz=dz zy=ʒ")),
    "lg": ("aeiou", (_LATIN, _BANTU, "ŋ=ŋ")),
    "ln": ("aeiouɛɔ", (_LATIN, _BANTU, "ɛ=ɛ ɔ=ɔ")),
    "zu": ("aeiou", (_LATIN, _BANTU, "tsh=tʃ hl=ɬ dl=ɮ gc=ǀ gq=ǃ gx=ǁ nc=ǀ nq=ǃ nx=ǁ ch=ǀ qh=ǃ xh=ǁ c=ǀ q=ǃ x=ǁ ph=p th=t kh=k bh=b ng=ŋ.g")),
    "xh": ("aeiou", (_LATIN, _BANTU, "tsh=tʃ hl=ɬ dl=ɮ gc=ǀ gq=ǃ gx=ǁ nc=ǀ nq=ǃ nx=ǁ ch=ǀ qh=ǃ xh=ǁ c=ǀ q=ǃ x=ǁ ph=p th=t kh=k bh=b rh=x ty=c dy=ɟ ng=ŋ.g")),
    "luo": ("aeiou", (_LATIN, _BANTU, "dh=ð th=θ ng=ŋ.g")),
    "ff": ("aeiou", (_LATIN, "c=tʃ j=dʒ ny=ɲ ñ=ɲ ŋ=ŋ ɓ=ɓ ɗ=ɗ ƴ=j y=j mb=m.b nd=n.d ng=ŋ.g nj=n.dʒ")),
    "wo": ("aeiouàéëó", (_LATIN, "c=c j=ɟ ñ=ɲ ŋ=ŋ x=x q=q é=e ë=ə ó=o y=j")),
    "om": ("aeiou", (_LATIN, "ch=tʃ sh=ʃ ny=ɲ dh=ɗ ph=p c=tʃ q=k x=t j=dʒ y=j '=ʔ ’=ʔ")),
    "so": ("aeiou", (_LATIN, "c=ʕ x=ħ q=q dh=ɖ sh=ʃ kh=χ j=dʒ y=j '=ʔ ’=ʔ")),
    "ha": ("aeiou", (_LATIN, "c=tʃ j=dʒ sh=ʃ ts=ts ƙ=k ɗ=ɗ ɓ=ɓ y=j ƴ=j 'y=j ’y=j ʼy=j '=ʔ ’=ʔ ʼ=ʔ")),
    "yo": ("aeẹioọu", (_LATIN, "ẹ=ɛ ọ=ɔ ṣ=ʃ gb=gb p=kp j=dʒ y=j")),
    "ig": ("aeiịoọuụ", (_LATIN, "ị=ɪ ọ=ɔ ụ=ʊ ṅ=ŋ ch=tʃ gb=gb kp=kp gh=ɣ gw=g.w kw=k.w nw=ŋ.w ny=ɲ sh=ʃ j=dʒ y=j")),
    "mt": ("aeiouàèìòù", (_LATIN, "ċ=tʃ ġ=dʒ għ= h= ħ=ħ q=ʔ x=ʃ ż=z z=ts ie=iː w=w")),
    "cy": ("aeiouwyâêîôûŵŷ", (_LATIN, "ch=χ dd=ð ff=f f=v ll=ɬ ng=ŋ ph=f rh=r th=θ w=u y=ə u=i c=k")),
    "ka": ("აეიოუ", ("ა=a ბ=b გ=g დ=d ე=ɛ ვ=v ზ=z თ=t ი=i კ=k ლ=l მ=m ნ=n ო=ɔ პ=p ჟ=ʒ რ=r ს=s ტ=t უ=u ფ=p ქ=k ღ=ɣ ყ=q შ=ʃ ჩ=tʃ ც=ts ძ=dz წ=ts ჭ=tʃ ხ=x ჯ=dʒ ჰ=h",)),
    "hy": ("աեէըիոօ", ("ու=u և=e.v ^ե=j.e ^ո=v.o ա=ɑ բ=b գ=g դ=d ե=e զ=z է=e ը=ə թ=t ժ=ʒ ի=i լ=l խ=χ ծ=ts կ=k հ=h ձ=dz ղ=ʁ ճ=tʃ մ=m յ=j ն=n շ=ʃ ո=o չ=tʃ պ=p ջ=dʒ ռ=r ս=s վ=v տ=t ր=ɾ ց=ts ւ=v փ=p ք=k օ=o ֆ=f",)),
    "ckb": ("اەێیۆو", ("وو=uː ا=aː ە=a ێ=e ی/V=j ^ی=j ی=iː ۆ=o ^و=w و/V=w و=u ڕ=r ڵ=l ڤ=v پ=p چ=tʃ ژ=ʒ گ=g ک=k ك=k ش=ʃ خ=x غ=ɣ ح=ħ ع=ʕ ق=q ه=h ھ=h ج=dʒ ئ= ز=z س=s ت=t د=d ر=ɾ ل=l م=m ن=n ب=b ف=f ي=iː ى=iː ة=a",)),
}

_CYRILLIC = "а=a б=b в=v г=g д=d е=e ж=ʒ з=z и=i й=j к=k л=l м=m н=n о=o п=p р=r с=s т=t у=u ф=f х=x ц=ts ч=tʃ ш=ʃ щ=ʃ.tʃ ъ= ы=ɨ ь= э=e ю=j.u я=j.a ё=j.o C>ю=u C>я=a C>ё=o '= ’= ʼ="
_TABLES.update({
    "uk": ("аеєиіїоуюя", (_CYRILLIC, "г=ɦ ґ=g и=ɪ і=i ї=j.i є=j.e C>є=e")),
    "be": ("аеёіоуыэюя", (_CYRILLIC, "г=ɣ ў=w і=i е=j.e C>е=e дз=dz дж=dʒ шч=ʃ.tʃ")),
    "bg": ("аеиоуъюя", (_CYRILLIC, "ъ=ɤ щ=ʃ.t")),
    "mk": ("аеиоу", (_CYRILLIC, "ѓ=ɟ ќ=c ѕ=dz џ=dʒ љ=ʎ њ=ɲ ј=j")),
    "sr": ("аеиоуaeiou", (_LATIN, _SLAVIC, "dž=dʒ ć=tɕ đ=dʑ lj=ʎ nj=ɲ", _CYRILLIC, "ђ=dʑ ћ=tɕ џ=dʒ љ=ʎ њ=ɲ ј=j")),
    "kk": ("аәеиоөуұүыіэюя", (_CYRILLIC, "ә=æ ғ=ʁ қ=q ң=ŋ ө=ø ұ=ʊ ү=y һ=h і=ɪ ы=ə у/V=w у=u")),
    "ky": ("аеиоөуүыэюя", (_CYRILLIC, "ң=ŋ ө=ø ү=y ж=dʒ ы=ɯ")),
    "tg": ("аеиӣоуӯэюя", (_CYRILLIC, "ғ=ʁ қ=q ӣ=i ӯ=ɵ ҳ=h ҷ=dʒ ъ=ʔ")),
    "mn": ("аеиоөуүыэюя", (_CYRILLIC, "ө=ɵ ү=u у=ʊ ж=dʒ з=dz х=x е=j.e C>е=e")),
})
_TABLES["bs"] = _TABLES["hr"]
_TABLES.update({
    "is": ("aáeéiíoóuúyýæö", (_LATIN, "þ=θ ð=ð æ=a.i á=a.u é=j.ɛ í=i ý=i y=ɪ i=ɪ ó=o.u ú=u u=ʏ ö=œ au=œ.i ei=e.i ey=e.i e=ɛ o=ɔ hv=k.v hj=ç hl=l hr=r hn=n ll=t.l fn=p.n fl=p.l pp=h.p tt=h.t kk=h.k ng=ŋ.k nk=ŋ.k x=k.s z=s w=v")),
    "lb": ("aeiouyäëéöü", (_LATIN, "sch=ʃ ch=x ck=k ^sp=ʃ.p ^st=ʃ.t ë=ə é=e ä=ɛ ö=ø ü=y z=ts tz=ts v=f w=v s/V=z ss=s éi=ɜ.ɪ äi=ɛ.ɪ ei=a.ɪ ai=a.ɪ ou=ə.ʊ au=a.ʊ ie=i.ə ue=u.ə ee=eː aa=aː oo=oː ng=ŋ nk=ŋ.k qu=k.v "
                           "b/$=p d/$=t g/$=k e/$=ə er/$=ɐ en/$=ə.n y=i")),
    "oc": ("aàáeèéiíïoòóuúü", (_LATIN, "lh=ʎ nh=ɲ ch=tʃ tg=dʒ tj=dʒ j=dʒ g/eiéèí=dʒ gu/eiéèí=g qu=k ç=s c/eiéèí=s ss=s v=b au=a.w eu=e.w òu=ɔ.w iu=i.w o=u ó=u ò=ɔ è=ɛ u=y a/$=ɔ as/$=ɔ.s h= x=t.s y=i")),
    "kea": ("aáàâãeéêiíoóôõuú", (_LATIN, "tx=tʃ dj=dʒ x=ʃ j=ʒ nh=ɲ lh=ʎ ñ=ŋ ch=ʃ ç=s c/eiéêí=s qu/eiéêí=k gu/eiéêí=g ss=s h= y=i")),
    "kam": ("aeiouĩũ", (_LATIN, _BANTU, "ĩ=e ũ=o th=ð ky=tʃ")),
    "nso": ("aeiouêô", (_LATIN, "tšh=tʃ tš=tʃ tsh=t.s tlh=t.ɬ tl=t.ɬ hl=ɬ kg=k.x ng=ŋ ny=ɲ š=ʃ ê=ɛ ô=ɔ j=dʒ y=j th=t ph=p kh=k g=x")),
    "umb": ("aeiou", (_LATIN, "ch=tʃ c=tʃ ny=ɲ nh=ɲ ñ=ŋ ng=ŋ.g j=dʒ y=j x=ʃ")),
})  # fmt: skip
# any other language: the commonest values of Latin letters across the world's spellings
_TABLES["*"] = ("aeiouɛɔəɨʉɪʊæøœɑ", (_LATIN, "ch=tʃ sh=ʃ zh=ʒ ng=ŋ ny=ɲ kh=x gh=ɣ th=t ph=p dh=d bh=b c=k j=dʒ y=j q=k '=ʔ ’=ʔ ʼ=ʔ ꞌ=ʔ š=ʃ ž=ʒ č=tʃ ǯ=dʒ ǰ=dʒ ñ=ɲ ʤ=dʒ ʧ=tʃ ʦ=ts ʣ=dz ɡ=g "
                         "ł=l đ=d ð=ð þ=θ ß=s ƙ=k ƥ=p ƭ=t ƈ=tʃ ƴ=j ƀ=b ŧ=θ ı=i ǝ=ə ɩ=ɪ ƒ=f ƣ=ɣ ĳ=i.j ʻ=ʔ"))

_IPA = set("æçðøħŋœǀǁǂǃɐɑɒɓɔɕɖɗɘəɛɜɞɟɠɢɣɤɥɦɧɨɪɬɭɮɯɰɱɲɳɴɵɶɸɹɺɻɽɾʀʁʂʃʄʈʉʊʋʌʍʎʏʐʑʒʔʕʘʙʛʜʝʟʡʢβθχ")


@functools.lru_cache(maxsize=None)
def _table(code: str):
    vowels, parts = _TABLES[code]
    entries: dict[tuple[bool, bool, str, str | None], list[str]] = {}
    for part in parts:
        for item in part.split():
            left, _, right = item.partition("=")
            start, after_consonant = left.startswith("^"), left.startswith("C>")
            letters, _, after = left.lstrip("^").removeprefix("C>").partition("/")
            entries[(start, after_consonant, letters, after or None)] = [s for s in right.split(".") if s]
    by_first: dict[str, list] = {}
    for (start, after_consonant, letters, after), sounds in entries.items():
        by_first.setdefault(letters[0], []).append((letters, start, after, sounds, after_consonant))
    for rows in by_first.values():  # longest first; among equals, the ones with a condition first
        rows.sort(key=lambda r: (-len(r[0]), not r[1], not r[4], r[2] is None))
    return set(vowels), by_first


def _once(sounds) -> list[str]:
    """A sound written twice in a row is said once."""
    return [s for s, _ in itertools.groupby(sounds)]


_FOREIGN_I = re.compile(r"I(?=[^\WA-Zı]*[ieöü])[^\WA-Zı]+$")  # India, Internet: vowels like these never follow ı in a Turkish word


def _table_read(word: str, code: str) -> list[str] | None:
    vowels, by_first = _table(code)
    w = unicodedata.normalize("NFC", word.strip())
    if code in ("tr", "az"):  # the capital of ı is I, and the capital of i is İ
        if not _FOREIGN_I.match(w):
            w = w.replace("I", "ı")
        w = w.replace("İ", "i").replace("I", "i")
    w = w.lower()
    out: list[str] = []
    i, n, known = 0, len(w), False

    def fits(row, at: int, text: str) -> bool:
        letters, start, after, _, after_consonant = row
        if not text.startswith(letters, at) or (start and at != 0):
            return False
        if after_consonant and (at == 0 or not text[at - 1].isalpha() or text[at - 1] in vowels or text[at - 1] in "ьъй"):
            return False
        if after is None:
            return True
        k = at + len(letters)
        nxt = text[k] if k < len(text) else "$"
        return nxt in after or ("V" in after and nxt in vowels) or ("C" in after and nxt != "$" and nxt not in vowels)

    while i < n:
        row = next((r for r in by_first.get(w[i], ()) if fits(r, i, w)), None)
        if row is None:  # an accent the table does not list: read the plain letter
            plain = unicodedata.normalize("NFD", w[i])[0]
            if plain != w[i] and plain in by_first:
                swapped = w[:i] + plain + w[i + 1 :]
                row = next((r for r in by_first[plain] if r[2] != "$" and fits(r, i, swapped)), None)  # an accented ending is not the weak one: café
        if row is None and code == "*" and w[i] in _IPA:
            row = (w[i], False, None, [w[i]])  # many spellings borrow phonetic letters; they mean themselves
        if row is None:
            if unicodedata.category(w[i])[0] == "L" and code != "*":
                return None  # a letter of another script
            i += 1
            continue
        known = True
        out += row[3]
        i += len(row[0])
    return _once(out) if known and out else None


# ---- the scripts of India: one layout, shifted per script -------------------------------------

_INDIC_BASE = {"hi": 0x0900, "mr": 0x0900, "ne": 0x0900, "bn": 0x0980, "as": 0x0980, "pa": 0x0A00, "gu": 0x0A80, "or": 0x0B00, "te": 0x0C00, "kn": 0x0C80, "ml": 0x0D00}
_INDIC_INHERENT = {"hi": "ə", "mr": "ə", "ne": "ʌ", "gu": "ə", "pa": "ə", "bn": "ɔ", "as": "ɔ", "or": "ɔ", "te": "a", "kn": "a", "ml": "a"}
_INDIC_DROPS = ("hi", "mr", "ne", "gu", "pa", "bn", "as")  # the carried vowel is not said at the end of a word
_INDIC_CONSONANTS = {
    0x15: "k", 0x16: "kʰ", 0x17: "g", 0x18: "gʱ", 0x19: "ŋ", 0x1A: "tʃ", 0x1B: "tʃʰ", 0x1C: "dʒ", 0x1D: "dʒʱ", 0x1E: "ɲ", 0x1F: "ʈ", 0x20: "ʈʰ", 0x21: "ɖ", 0x22: "ɖʱ", 0x23: "ɳ",
    0x24: "t", 0x25: "tʰ", 0x26: "d", 0x27: "dʱ", 0x28: "n", 0x29: "n", 0x2A: "p", 0x2B: "pʰ", 0x2C: "b", 0x2D: "bʱ", 0x2E: "m", 0x2F: "j", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "ɭ",
    0x34: "ɻ", 0x35: "ʋ", 0x36: "ʃ", 0x37: "ʂ", 0x38: "s", 0x39: "ɦ",
    0x58: "q", 0x59: "x", 0x5A: "ɣ", 0x5B: "z", 0x5C: "ɽ", 0x5D: "ɽʱ", 0x5E: "f", 0x5F: "j",
}  # fmt: skip
_INDIC_VOWELS = {0x05: None, 0x06: "aː", 0x07: "i", 0x08: "iː", 0x09: "u", 0x0A: "uː", 0x0B: "r.i", 0x0D: "ɛ", 0x0E: "e", 0x0F: "eː", 0x10: "ɛː", 0x11: "ɔ", 0x12: "o", 0x13: "oː", 0x14: "ɔː"}
_INDIC_SIGNS = {0x3E: "aː", 0x3F: "i", 0x40: "iː", 0x41: "u", 0x42: "uː", 0x43: "r.i", 0x45: "ɛ", 0x46: "e", 0x47: "eː", 0x48: "ɛː", 0x49: "ɔ", 0x4A: "o", 0x4B: "oː", 0x4C: "ɔː"}
_INDIC_NUKTA = {0x15: "q", 0x16: "x", 0x17: "ɣ", 0x1C: "z", 0x21: "ɽ", 0x22: "ɽʱ", 0x2B: "f", 0x2F: "j"}  # by letter, not by sound: the dotted Bengali ya is j
_INDIC_DROPS_INSIDE = ("hi", "mr", "ne", "gu", "pa")  # Bengali and Assamese keep the carried vowel inside a word
_INDIC_OWN = {
    "bn": {0x2F: "dʒ", 0x5F: "j", 0x38: "ʃ", 0x37: "ʃ", 0x35: "b", 0x10: "o.i", 0x14: "o.u", 0x48: "o.i", 0x4C: "o.u", 0x0F: "e", 0x13: "o", 0x47: "e", 0x4B: "o", 0x06: "a", 0x3E: "a", 0x4E: "t"},
    "as": {0x2F: "dʒ", 0x5F: "j", 0x38: "x", 0x37: "x", 0x36: "x", 0x1A: "s", 0x1B: "s", 0x70: "r", 0x71: "w", 0x10: "o.i", 0x14: "o.u", 0x48: "o.i", 0x4C: "o.u", 0x0F: "e", 0x13: "o", 0x47: "e", 0x4B: "o", 0x06: "a", 0x3E: "a", 0x4E: "t"},
    "or": {0x2F: "dʒ", 0x5F: "j", 0x06: "a", 0x3E: "a", 0x0F: "e", 0x13: "o", 0x47: "e", 0x4B: "o", 0x10: "o.i", 0x14: "o.u", 0x48: "o.i", 0x4C: "o.u", 0x71: "w"},
    "mr": {0x10: "ə.i", 0x14: "ə.u", 0x48: "ə.i", 0x4C: "ə.u"},
    "ne": {0x10: "ʌ.i", 0x14: "ʌ.u", 0x48: "ʌ.i", 0x4C: "ʌ.u", 0x06: "a", 0x3E: "a"},
    "te": {0x10: "a.i", 0x14: "a.u", 0x48: "a.i", 0x4C: "a.u", 0x39: "h"},
    "kn": {0x10: "a.i", 0x14: "a.u", 0x48: "a.i", 0x4C: "a.u", 0x39: "h"},
    "ml": {0x10: "a.i", 0x14: "a.u", 0x48: "a.i", 0x4C: "a.u", 0x39: "h", 0x7A: "ɳ", 0x7B: "n", 0x7C: "r", 0x7D: "l", 0x7E: "ɭ", 0x7F: "k", 0x57: "u"},
    "pa": {0x70: "n", 0x71: "", 0x39: "h"},
}  # fmt: skip
_VOWELISH = set("aeiouɔəʌɛ")


def _indic_read(word: str, code: str) -> list[str] | None:
    base, inherent, own = _INDIC_BASE[code], _INDIC_INHERENT[code], _INDIC_OWN.get(code, {})
    out: list[str] = []  # sounds; a carried vowel is marked by a trailing "?" until it is kept or dropped
    seen = False
    last = -1  # the last consonant letter
    for ch in unicodedata.normalize("NFC", word.strip()):
        k = ord(ch) - base
        if not 0 <= k < 0x80:
            if unicodedata.category(ch)[0] == "L":
                return None
            continue
        seen = True
        carried = bool(out) and out[-1].endswith("?")
        if k in own and k not in _INDIC_SIGNS and k not in _INDIC_VOWELS and k not in _INDIC_CONSONANTS:
            if own[k]:
                out.append(own[k])
        elif k in _INDIC_CONSONANTS:
            out += [own.get(k, _INDIC_CONSONANTS[k]), inherent + "?"]
            last = k
        elif k in _INDIC_VOWELS:
            v = own.get(k, _INDIC_VOWELS[k]) or inherent
            out += v.split(".")
        elif k in _INDIC_SIGNS:
            if carried:
                out.pop()
            out += own.get(k, _INDIC_SIGNS[k]).split(".")
        elif k == 0x4D:  # the sign that takes the carried vowel away
            if carried:
                out.pop()
        elif k == 0x3C:  # a dot under the consonant: a borrowed sound
            j = len(out) - (2 if carried else 1)
            if j >= 0:
                out[j] = _INDIC_NUKTA.get(last, out[j])
        elif k in (0x01, 0x02):  # nasal signs
            out.append("n")
        elif k == 0x03:
            out.append("h")
    if not seen:
        return None
    drops = code in _INDIC_DROPS
    if drops and len(out) > 2 and out[-1].endswith("?"):
        out.pop()
    if code in _INDIC_DROPS_INSIDE:  # a carried vowel between two consonants that each have a vowel on the other side is dropped too
        is_v = lambda s: s.rstrip("?")[:1] in _VOWELISH
        for i in range(len(out) - 3, 1, -1):
            if out[i].endswith("?") and not is_v(out[i - 1]) and is_v(out[i - 2]) and not is_v(out[i + 1]) and i + 2 < len(out) and is_v(out[i + 2]):
                del out[i]
    return _once(filter(None, (s.rstrip("?") for s in out))) or None


# Danish and Irish spell far from how they sound; these tables catch the regular part of it.
_TABLES.update({
    "da": ("aeiouyåæø", (_LATIN,
        "hv=v hj=j gj=j sj=ɕ ch=ɕ ng=ŋ nk=ŋ.k ld=l nd=n dt=t ds=s rd/$=ɐ d/$=ð ck=k c/eiyæø=s z=s w=v x=k.s q=k "
        "å=ɔ æ=ɛ ø=ø y=y ej=a.j aj=a.j øj=ɔ.j eg/$=a.j ig/$=i av/C=a.w ov/C=ɔ.w v/$=w "
        "e/$=ə en/$=ə.n er/$=ɐ et/$=ə.ð ede/$=ə.ð.ə r/$=ɐ r/C=ɐ g/$= "
        "^og/$=ɔ ^jeg/$=j.a.j ^det/$=d.e ^de/$=d.i ^er/$=ɛ.ɐ ^at/$=a ^af/$=a ^med/$=m.ɛ.ð ^mig/$=m.a.j ^dig/$=d.a.j ^sig/$=s.a.j ^ikke/$=e.k.ə ^til/$=t.e ^have/$=h.a")),
    "ga": ("aeiouáéíóú", (_LATIN,
        "bhf=w mb=m gc=ɡ nd=n ng=ŋ bp=b dt=d ^ts=t bh=v mh=v ch=x dh=ɣ gh=ɣ fh= ph=f sh=h th=h c=k ll=l nn=n rr=r "
        "s/eiéí=ʃ dh/$= gh/$= th/$= adh/$=ə eadh/$=ə igh/$=i idh/$=i aigh/$=i aidh/$=i "
        "adh=a.j agh=a.j amh=a.w abh=a.w omh=o ogh=o.w umh=u "
        "aoi=i ao=i eoi=o eo=o iai=i.ə ia=i.ə uai=u.ə ua=u.ə ea=a eá=a éa=e ai=a ái=a aí=i ei=e éi=e oi=o ói=o oí=i ui=i úi=u uí=i io=i ío=i iu=u iú=u "
        "á=a é=e í=i ó=o ú=u")),
})  # fmt: skip

# ---- Lao: spelled as said, but five vowels are written before the consonant they follow ---------

_LAO_BEFORE = "ເແໂໃໄ"
_LAO_SONORANT = "ງຍນມລວ"
_LAO_SIGNS = "ະັາຳິີຶືຸູົໍຽ"
_TABLES["lo"] = (_LAO_SIGNS + _LAO_BEFORE, (
    "ກ=k ຂ=kʰ ຄ=kʰ ງ=ŋ ຈ=tɕ ສ=s ຊ=s ຍ=ɲ ຍ/$=j ດ=d ຕ=t ຖ=tʰ ທ=tʰ ນ=n ບ=b ປ=p ຜ=pʰ ຝ=f ພ=pʰ ຟ=f ມ=m ຢ=j ຣ=r ລ=l ວ=w ຫ=h ຮ=h ໜ=n ໝ=m "
    "ຫງ=ŋ ຫຍ=ɲ ຫນ=n ຫມ=m ຫລ=l ຫຼ=l ຫວ=w ຼ=l ອ/V= ອ=ɔ "
    "ເົາ=a.w ເຍ=i.ə ເັຍ=i.ə ເືອ=ɯ.ə ເຶອ=ɯ.ə ເີ=ɤ ເິ=ɤ ເາະ=ɔ ເັ=e ເະ=e ເ=e ແັ=ɛ ແະ=ɛ ແ=ɛ ໂະ=o ໂ=o ໃ=a.j ໄ=a.j "
    "ົວະ=u.ə ົວ=u.ə ັວ=u.ə ົ=o ັ=a ະ=a າ=a ຳ=a.m ິ=i ີ=i ຶ=ɯ ື=ɯ ຸ=u ູ=u ໍ=ɔ ຽ=i.ə",
))  # fmt: skip


def _lao_read(word: str) -> list[str] | None:
    w = [c for c in unicodedata.normalize("NFC", word.strip()).replace("ເເ", "ແ") if c not in "່້໊໋໌ໆ"]
    out: list[str] = []
    i = 0
    while i < len(w):
        if w[i] in _LAO_BEFORE and i + 1 < len(w) and ("ກ" <= w[i + 1] <= "ຮ" or w[i + 1] in "ໜໝ"):
            k = i + 2  # the consonant the vowel belongs to, with ຫ before a sonorant and a following ຼ
            if w[i + 1] == "ຫ" and k < len(w) and w[k] in _LAO_SONORANT + "ຼ":
                k += 1
            if k < len(w) and w[k] == "ຼ":
                k += 1
            out += w[i + 1 : k] + [w[i]]
            i = k
        else:
            out.append(w[i])
            i += 1
    return _table_read("".join(out), "lo")


# ---- Burmese: a consonant, its vowel signs, and a closing consonant that changes the vowel ------

_MY_CONS = {
    "က": "k", "ခ": "kʰ", "ဂ": "g", "ဃ": "g", "င": "ŋ", "စ": "s", "ဆ": "s", "ဇ": "z", "ဈ": "z", "ဉ": "ɲ", "ည": "ɲ", "ဋ": "t", "ဌ": "tʰ", "ဍ": "d", "ဎ": "d", "ဏ": "n",
    "တ": "t", "ထ": "tʰ", "ဒ": "d", "ဓ": "d", "န": "n", "ပ": "p", "ဖ": "pʰ", "ဗ": "b", "ဘ": "b", "မ": "m", "ယ": "j", "ရ": "j", "လ": "l", "ဝ": "w", "သ": "θ", "ဟ": "h", "ဠ": "l", "အ": "",
}  # fmt: skip
_MY_OWN_VOWEL = {"ဣ": "i", "ဤ": "i", "ဥ": "u", "ဦ": "u", "ဧ": "e", "ဩ": "ɔ", "ဪ": "ɔ", "၏": "i", "ဿ": "θ"}
_MY_PALATAL = {"k": "tɕ", "kʰ": "tɕʰ", "g": "dʑ"}
_MY_ASAT, _MY_STACK = "\u103a", "\u1039"
_MY_CLOSE = {"က": "K", "င": "NG", "စ": "S", "ည": "NY", "ဉ": "NYN", "တ": "T", "ပ": "T", "န": "N", "မ": "N", "ယ": "Y"}


def _burmese_read(word: str) -> list[str] | None:
    w = [c for c in unicodedata.normalize("NFC", word.strip()) if c not in "\u1037\u1038\u200b\u200c"]  # tone marks carry no sound of their own
    out: list[str] = []
    i, n, seen = 0, len(w), False
    at = lambda k: w[k] if k < n else ""
    while i < n:
        c = w[i]
        if c in _MY_OWN_VOWEL:
            out.append(_MY_OWN_VOWEL[c]); seen = True; i += 1
            continue
        if c not in _MY_CONS:
            if unicodedata.category(c)[0] == "L":
                return None
            i += 1
            continue
        seen = True
        first = _MY_CONS[c]
        i += 1
        signs = ""
        while at(i) and "\u102b" <= at(i) <= "\u103e" and at(i) not in (_MY_ASAT, _MY_STACK) or at(i) == "\u1036":
            signs += w[i]
            i += 1
        glide_j, glide_w, breathy = any(x in signs for x in "\u103b\u103c"), "\u103d" in signs, "\u103e" in signs
        if at(i) == _MY_ASAT:  # the sign that closes an open vowel, as in ော်
            i += 1
        close = ""
        if at(i) in _MY_CONS and at(i + 1) in (_MY_ASAT, _MY_STACK):
            close = _MY_CLOSE.get(w[i], "X")
            i += 2
            if at(i) == _MY_STACK:  # the closing consonant written above the next one
                i += 1
        elif "\u1036" in signs:
            close = "N"
        e, aa, ih, uh, ai = "\u1031" in signs, any(x in signs for x in "\u102b\u102c"), any(x in signs for x in "\u102d\u102e"), any(x in signs for x in "\u102f\u1030"), "\u1032" in signs
        base = "ɔ" if e and aa else "o" if ih and uh else "e" if e else "ɛ" if ai else "a" if aa else "i" if ih else "u" if uh else ""
        w_is_vowel = glide_w and not base and close in ("T", "N")
        if close == "K":
            rhyme = ["a", "u"] if base == "ɔ" else ["a", "i"] if base == "o" else ["ɛ"]
        elif close == "NG":
            rhyme = ["a", "u", "n"] if base == "ɔ" else ["a", "i", "n"] if base == "o" else ["i", "n"]
        elif close in ("S", "NY"):
            rhyme = ["i"]
        elif close == "NYN":
            rhyme = ["i", "n"]
        elif close in ("T", "N"):
            rhyme = ["e", "i"] if base == "i" else ["o", "u"] if base == "u" else ["u"] if w_is_vowel else [base or "a"]
            if close == "N":
                rhyme.append("n")
        elif close == "Y":
            rhyme = ["ɛ"]
        else:
            rhyme = [base or "a"]
        if breathy and c in "ရယ" or (breathy and glide_j and c == "သ"):
            first = "ʃ"
        elif glide_j:
            first = _MY_PALATAL.get(first, first)
            if first not in _MY_PALATAL.values():
                out.append(first); first = "j"
        if first:
            out.append(first)
        if glide_w and not w_is_vowel:
            out.append("w")
        out += rhyme
    if not seen:
        return None
    return _once(out) or None


# ---- Khmer: each consonant belongs to one of two series, and the series picks the vowel's value -

_KM_CONS = {  # sound, series (1 or 2)
    "ក": ("k", 1), "ខ": ("kʰ", 1), "គ": ("k", 2), "ឃ": ("kʰ", 2), "ង": ("ŋ", 2), "ច": ("c", 1), "ឆ": ("cʰ", 1), "ជ": ("c", 2), "ឈ": ("cʰ", 2), "ញ": ("ɲ", 2),
    "ដ": ("d", 1), "ឋ": ("tʰ", 1), "ឌ": ("d", 2), "ឍ": ("tʰ", 2), "ណ": ("n", 1), "ត": ("t", 1), "ថ": ("tʰ", 1), "ទ": ("t", 2), "ធ": ("tʰ", 2), "ន": ("n", 2),
    "ប": ("b", 1), "ផ": ("pʰ", 1), "ព": ("p", 2), "ភ": ("pʰ", 2), "ម": ("m", 2), "យ": ("j", 2), "រ": ("r", 2), "ល": ("l", 2), "វ": ("ʋ", 2),
    "ស": ("s", 1), "ហ": ("h", 1), "ឡ": ("l", 1), "អ": ("ʔ", 1),
}  # fmt: skip
_KM_SONORANT = "ងញនមយរលវណ"
_KM_VOWEL = {  # first-series value, second-series value
    "": ("ɑ", "ɔ"), "ា": ("a", "i.ə"), "ិ": ("e", "i"), "ី": ("ə.j", "i"), "ឹ": ("ə", "ɨ"), "ឺ": ("ə.ɨ", "ɨ"), "ុ": ("o", "u"), "ូ": ("o.u", "u"), "ួ": ("u.ə", "u.ə"),
    "ើ": ("a.ə", "ə"), "ឿ": ("ɨ.ə", "ɨ.ə"), "ៀ": ("i.ə", "i.ə"), "េ": ("e", "e"), "ែ": ("a.e", "ɛ"), "ៃ": ("a.j", "ɨ.j"), "ោ": ("a.o", "o"), "ៅ": ("a.w", "ɨ.w"),
    "ុំ": ("o.m", "u.m"), "ំ": ("ɑ.m", "u.m"), "ាំ": ("a.m", "o.ə.m"), "ះ": ("a.h", "e.ə.h"), "ុះ": ("o.h", "u.h"), "េះ": ("e.h", "i.h"), "ោះ": ("ɑ.h", "u.ə.h"),
    "ិះ": ("e.h", "i.h"), "ាះ": ("a.h", "e.ə.h"), "ឹះ": ("ə.h", "ɨ.h"), "ែះ": ("a.e.h", "ɛ.h"),
}  # fmt: skip
_KM_OWN_VOWEL = {"ឥ": "ʔ.e", "ឦ": "ʔ.ə.j", "ឧ": "ʔ.u", "ឩ": "ʔ.u", "ឪ": "ʔ.ə.w", "ឫ": "r.ɨ", "ឬ": "r.ɨ", "ឭ": "l.ɨ", "ឮ": "l.ɨ", "ឯ": "ʔ.a.e", "ឰ": "ʔ.a.j", "ឱ": "ʔ.a.o", "ឲ": "ʔ.a.o", "ឳ": "ʔ.a.w"}
_KM_COENG = "\u17d2"
_KM_LAST = {"s": "h", "r": "", "d": "t", "b": "p", "c": "c", "ʋ": "w"}  # how a closing consonant is said


def _khmer_read(word: str) -> list[str] | None:
    w = [c for c in unicodedata.normalize("NFC", word.strip()) if c not in "\u200b\u200c\u200d\u17cc\u17ce\u17cf\u17d0\u17d1\u17dd"]
    n = len(w)
    groups: list[tuple[list[str], int, str | None, bool]] = []  # onset sounds, series, vowel signs (None: none written), marked as closing
    i, seen = 0, False
    while i < n:
        c = w[i]
        if c in _KM_OWN_VOWEL:
            groups.append((_KM_OWN_VOWEL[c].split("."), 1, "-", False))
            seen = True
            i += 1
            continue
        if c not in _KM_CONS:
            if unicodedata.category(c)[0] == "L" and not "\u1780" <= c <= "\u17ff":
                return None
            i += 1
            continue
        seen = True
        sound, series = _KM_CONS[c]
        onset = [sound]
        base_sonorant = c in _KM_SONORANT
        i += 1
        signs = ""
        silent = closing = False
        while i < n:
            if w[i] == "\u17cb":  # sits on the consonant that closes a syllable
                closing = True
                i += 1
            elif w[i] == _KM_COENG and i + 1 < n and w[i + 1] in _KM_CONS:
                sub, sub_series = _KM_CONS[w[i + 1]]
                onset.append(sub)
                if base_sonorant or w[i + 1] not in _KM_SONORANT:
                    series = sub_series  # the stop of a cluster decides the series
                    base_sonorant = w[i + 1] in _KM_SONORANT
                i += 2
            elif w[i] == "\u17c9":
                series = 1
                i += 1
            elif w[i] == "\u17ca":
                series = 2
                i += 1
            elif w[i] == "\u17cd":
                silent = True
                i += 1
            elif "\u17b6" <= w[i] <= "\u17c8":
                signs += w[i]
                i += 1
            else:
                break
        if silent:
            continue  # a consonant marked as not said
        if onset[0] == "b" and len(onset) > 1:
            onset[0] = "p"
        groups.append((onset, series, signs or None, closing))
    if not seen:
        return None
    out: list[str] = []
    open_syllable = written = False
    for k, (onset, series, signs, closing) in enumerate(groups):
        if signs == "-":  # a vowel letter of its own
            out += onset
            open_syllable = written = True
            continue
        nxt = groups[k + 1] if k + 1 < len(groups) else None
        if signs is None and len(onset) == 1 and open_syllable and (closing or written or nxt is None or nxt[2] is not None):
            out.append(_KM_LAST.get(onset[0], onset[0]) if nxt is None else onset[0])  # closes the syllable before it
            open_syllable = False
            continue
        value = _KM_VOWEL.get(signs or "")
        if value is None:  # an unlisted pile of signs: read them one by one
            value = (".".join(_KM_VOWEL[x][0] for x in signs if x in _KM_VOWEL), ".".join(_KM_VOWEL[x][1] for x in signs if x in _KM_VOWEL))
        out += onset + [x for x in value[series - 1].split(".") if x]
        open_syllable = not (signs and signs[-1] in "ំះ")
        written = signs is not None
    return _once(filter(None, out)) or None


# ---- Ethiopic: every character is a consonant row and a vowel column ---------------------------

_ETHIOPIC_ROWS = ["h", "l", "h", "m", "s", "r", "s", "ʃ", "k", "k.w", "k", "k.w", "b", "v", "t", "tʃ", "h", "h.w", "n", "ɲ", "", "k", "k.w", "h", "h.w", "w", "", "z", "ʒ", "j", "d", "ɖ",
                  "dʒ", "g", "g.w", "ŋ", "t", "tʃ", "p", "ts", "ts", "f", "p"]  # fmt: skip
_ETHIOPIC_VOWELS = ["ə", "u", "i", "a", "e", "ɨ", "o", "a"]


def _ethiopic_read(word: str) -> list[str] | None:
    out: list[str] = []
    chars = [c for c in word.strip() if unicodedata.category(c)[0] == "L"]
    for at, ch in enumerate(chars):
        k = ord(ch) - 0x1200
        if not 0 <= k < 8 * len(_ETHIOPIC_ROWS):
            return None
        row, col = divmod(k, 8)
        consonant = _ETHIOPIC_ROWS[row]
        out += [s for s in consonant.split(".") if s]
        if col == 7 and consonant:
            out.append("w")
        vowel = "a" if col == 0 and row in (0, 2, 16, 20, 26) else _ETHIOPIC_VOWELS[col]
        if col == 5 and at == len(chars) - 1 and consonant:
            continue  # the sixth form at the end of a word is the bare consonant
        out.append(vowel)
    return out or None


LANGUAGES: tuple[str, ...] = tuple(sorted((set(_TABLES) - {"*"}) | set(_INDIC_BASE) | {"am", "my", "km"}))
_ROMANIZER: list = []


def romanize(word: str) -> str:
    """A word in any script as Latin letters (through the optional package uroman); Latin-script words are returned as they are."""
    if not any(unicodedata.category(c)[0] == "L" and not unicodedata.name(c, "").startswith("LATIN") and c not in _IPA for c in word):
        return word
    if not _ROMANIZER:
        try:
            import uroman
        except ImportError as e:  # pragma: no cover
            raise ImportError('text in a script without a reader of its own needs uroman: pip install "ciada[any]"') from e
        _ROMANIZER.append(uroman.Uroman())
    return "".join(c for c in _ROMANIZER[0].romanize_string(word).lower() if unicodedata.category(c)[0] in "LM") or word


def counts(word: str) -> bool:
    """Is there a digit or another numeral in it? One written small (a note, a tone, a power) is none."""
    return any(unicodedata.category(c)[0] == "N" and not unicodedata.decomposition(c).startswith(("<super>", "<sub>")) for c in word)


def read_any(word: str) -> list[str] | None:
    """Sounds of a word in a language without a table: its letters at their commonest values, other scripts turned into Latin letters first.
    None for one with a number in it: half a word would be worse than none, the recording fills it in."""
    if counts(word):
        return None
    return _table_read(romanize(word), "*")


def read(word: str, language: str) -> list[str] | None:
    """Sounds of one written word, or None when it holds a number, or letters the language's table does not know."""
    if counts(word):
        return None
    if language == "lo":
        return _lao_read(word)
    if language == "my":
        return _burmese_read(word)
    if language == "km":
        return _khmer_read(word)
    if language in _TABLES:
        return _table_read(word, language)
    if language in _INDIC_BASE:
        return _indic_read(word, language)
    if language == "am":
        return _ethiopic_read(word)
    raise ValueError(f"no table for {language!r}")

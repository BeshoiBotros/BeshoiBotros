# APEX DRIFT

<div dir="rtl">

لعبة دريفت ثلاثية الأبعاد للمتصفح بواجهة عربية. اختر سيارتك وقُد على طريق **كوستا فيرا** الساحلي بطول 2.78 كم. ابدأ بتسجيل لفة نظيفة ثم حاول ربط الانزلاقات للحصول على مضاعف أعلى. تُحفظ أفضل نتيجة على جهازك.

**[تحميل اللعبة للتشغيل من ملف واحد](https://github.com/BeshoiBotros/BeshoiBotros/raw/refs/heads/apex-drift/APEX-DRIFT.zip)**

فك الضغط وافتح ملف <code>APEX-DRIFT.html</code> في متصفح حديث يدعم WebGL 2 مع تفعيل تسريع الرسومات. بعد التحميل لا تحتاج إلى اتصال بالإنترنت أو تثبيت مكتبات. على الهاتف يُفضّل اللعب بالعرض عبر خادم ويب.

![صورة من شاشة اختيار السيارة](docs/garage.png)

## التحكم

| الوظيفة | الأزرار |
| --- | --- |
| التسارع | W أو ↑ |
| الفرامل ثم الرجوع للخلف | S أو ↓ |
| التوجيه | A و D أو ← و → |
| فرامل اليد | Space |
| تبديل الكاميرا | C |
| إعادة السيارة إلى الطريق | R |
| إيقاف مؤقت والعودة إلى قائمة السيارات | Esc |
| كتم الصوت أو تشغيله | M |
| ملء الشاشة | F |

## أول دريفت

عند اقترابك من أول منعطف يمين، ابدأ التوجيه واضغط فرامل اليد لأقل من نصف ثانية. اترك فرامل اليد، وخفّف التسارع ووجّه بعكس الانزلاق حسب الحاجة. تظهر نقاط السلسلة عندما تتجاوز زاوية الانزلاق 9 درجات وأنت تتقدم بسرعة أكبر من 6 م/ث. اربط الانزلاقات خلال ثانية ونصف لزيادة المضاعف حتى خمسة أضعاف. تُضاف النقاط إلى رصيدك بعد انتهاء السلسلة. الاصطدام القوي يفقدك نقاط السلسلة الجارية.

![لقطة من داخل اللعبة](docs/drive.png)

تستخدم اللعبة نموذجًا مبسطًا لفيزياء المحورين مع تماسك جانبي غير خطي وانتقال الوزن ومساعدة للتوجيه العكسي. تختلف قوة المحرك والوزن والتماسك والاستجابة لفرامل اليد بين السيارات. جميع السيارات والمسار خيالية. اللعبة فردية، وتتيح القيادة الحرة وتسجيل زمن اللفة ونقاط الدريفت.

</div>

## Development

Use Node.js 22 or newer. Run these commands in the project directory.

```sh
npm ci
npm test
npm run dev
```

- `npm run build` produces a static site in `dist/` with relative URLs.
- `npm run offline` also packs the textures, fonts, scripts and notices into `dist/APEX-DRIFT.html`. To refresh the download, run `zip -j APEX-DRIFT.zip dist/APEX-DRIFT.html`.
- Physics runs at a fixed 120 Hz. Node tests exercise lap tracking, drift scoring, collisions and reversing. The renderer requires WebGL 2.
- The game lives on the independent `apex-drift` branch. The profile's `main` branch is separate.

## Credits

Car models, route, procedural trees, road geometry, interface, sounds and driving code were created for this game. The following photographic assets come from [Poly Haven](https://polyhaven.com/license) under CC0.

- [Kloppenheim 06 Pure Sky](https://polyhaven.com/a/kloppenheim_06_puresky)
- [Asphalt 02](https://polyhaven.com/a/asphalt_02) diffuse and OpenGL normal map
- [Cliff Side](https://polyhaven.com/a/cliff_side)
- [Coast Land Rocks 01](https://polyhaven.com/a/coast_land_rocks_01)

[Three.js](https://threejs.org/) is MIT licensed. Barlow Condensed, Cairo and Chakra Petch are distributed by Fontsource under the SIL Open Font License. Notices are in [THIRD_PARTY.txt](THIRD_PARTY.txt) and embedded in the portable edition.

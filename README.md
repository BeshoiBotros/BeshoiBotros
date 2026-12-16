# APEX DRIFT

<div dir="rtl">

لعبة دريفت ثلاثية الأبعاد للمتصفح بواجهة عربية. اختر سيارة من خمس سيارات وجرّب القيادة في مدينة ليلية أو على طريق ساحلي أو داخل ساحة تدريب. تحفظ اللعبة أفضل نتيجة لكل خريطة على جهازك.

تبدأ اللعبة بسيارة مستوحاة من **BMW M4 Competition G82** بدفع خلفي وقوة 510 أحصنة مترية. جرّب **M5 Competition F90** إذا أردت دفعًا رباعيًا متغير التوزيع وقوة 625 حصانًا متريًا. تختلف السيارتان في الكتلة وقاعدة العجلات واستجابة المحرك والتماسك. تتوفر أيضًا Kairo GT وStrada V8 وNebula RS.

**[تحميل اللعبة للتشغيل من ملف واحد](https://github.com/BeshoiBotros/BeshoiBotros/raw/refs/heads/apex-drift/APEX-DRIFT.zip)**

فك الضغط وافتح ملف <code>APEX-DRIFT.html</code> في متصفح حديث يدعم WebGL 2 مع تفعيل تسريع الرسومات. بعد التحميل لا تحتاج إلى اتصال بالإنترنت أو تثبيت مكتبات. على الهاتف يُفضّل اللعب بالعرض عبر خادم ويب.

![صورة من شاشة اختيار السيارة](docs/garage.png)

## الخرائط

- **Nova City** مدينة ليلية بأسفلت رطب وتماسك أقل من ساحة التدريب. يمكنك التجول فيها بحرية. تضم سبعة شوارع في كل اتجاه، مع تقاطعات وإشارات وواجهات محلات مضاءة وانعكاسات على الأسفلت. لا توجد حركة مرور أو سيارات منافسة.
- **Costa Vera** طريق ساحلي متعرج بطول 2.78 كم. أكمل لفة لتسجيل زمنك، ثم جرّب ربط الانزلاقات بين المنعطفات.
- **Drift Park** ساحة نهارية فيها ثلاث دوائر دريفت ومساران للتعرج. الأقماع علامات تدريب يمكن عبورها.

اضغط اسم الخريطة في شاشة البداية أو استخدم الأرقام 1 و2 و3. يمكنك الرجوع لاختيار خريطة أخرى من قائمة الإيقاف المؤقت.

![ساحة التدريب](docs/park.png)

## التحكم

| الوظيفة | الأزرار |
| --- | --- |
| التسارع | W أو ↑ |
| الفرامل، وللرجوع اضغط مجددًا بعد التوقف | S أو ↓ |
| التوجيه | A و D أو ← و → |
| فرامل اليد الخلفية للدريفت | Space |
| تخفيف التوجيه أو البنزين أو الفرامل أثناء الضغط | Shift مع الزر المطلوب |
| التبديل بين أوضاع الثبات | V أو زر الوضع بجوار العداد |
| تبديل الكاميرا | C |
| إعادة السيارة إلى الطريق | R |
| إيقاف مؤقت والعودة إلى قائمة السيارات | Esc |
| كتم الصوت أو تشغيله | M |
| ملء الشاشة | F |

مع يد تحكم قياسية، استخدم العصا اليسرى للتوجيه والزناد الأيمن للبنزين والأيسر للفرامل وزر A لفرامل اليد. يتيح الزنادان تدرجًا في الضغط. تظهر أزرار اللمس على الهواتف.

## اختيار إعدادات القيادة

- **ثبات كامل** يقلّل عزم الدفع عند فقدان التماسك ويساعد على تصحيح الانزلاق. ابدأ به في شوارع المدينة، خصوصًا أثناء الفرملة.
- **رياضي** يسمح بزاوية انزلاق أكبر قبل تدخل المساعدة. جرّب الـM4 في ساحة التدريب على سرعة 55 إلى 65 كم/س، ثم لف واضغط Space لنحو نصف ثانية. اترك فرامل اليد وخفّف البنزين وعدّل التوجيه مع عودة التماسك.
- **بدون مساعدة** يعطّل تصحيح التوجيه والتحكم في الجر والثبات. يبقى مانع انغلاق الفرامل ABS فعالًا، وقد تدور السيارة بالكامل عند المبالغة في البنزين أو فرامل اليد.

يعرض العداد سرعة دوران المحرك والتسارع الجانبي. تظهر إشارات ABS أو TC أو DSC عند تدخل مانع الانغلاق أو التحكم في الجر أو الثبات. عند الجمع بين الفرامل العادية والبنزين أو فرامل اليد، تعطي اللعبة الأولوية للفرامل العادية.

![سيارة M5 في المدينة](docs/m5.png)

## احتساب النقاط

تظهر نقاط السلسلة عندما تنزلق الإطارات الخلفية وتتجاوز زاوية انزلاق السيارة 9 درجات وأنت تتقدم بسرعة أكبر من 6 م/ث. اربط الانزلاقات خلال ثانية ونصف لزيادة المضاعف حتى خمسة أضعاف. تُضاف النقاط إلى رصيدك بعد انتهاء السلسلة. الاصطدام القوي يفقدك نقاط السلسلة الجارية.

![لقطة من داخل اللعبة](docs/drive.png)

هذه لعبة مستقلة. رسومات السيارتين تقريبية، والفيزياء تستند إلى مواصفات BMW المنشورة مع تقديرات للإطارات والتعليق وأنظمة التحكم. راجع [مصادر البيانات ونتائج القياس وحدود المحاكاة](PHYSICS.md).

</div>

## Development

Use Node.js 22 or newer. Run these commands in the project directory.

```sh
npm ci
npm test
npm run bench
npm run dev
```

- `npm run build` produces a static site in `dist/` with relative URLs.
- `npm run offline` also packs the textures, fonts, scripts and notices into `dist/APEX-DRIFT.html`. To refresh the download, run `zip -j APEX-DRIFT.zip dist/APEX-DRIFT.html`.
- Physics runs at a fixed 120 Hz. Node tests exercise lap tracking, drift scoring, collisions and reversing. The renderer requires WebGL 2.
- The game lives on the independent `apex-drift` branch. The profile's `main` branch is separate.

## Credits

Car models, roads, architecture, procedural trees, road geometry, interface, sounds and driving code were created for this game. The following photographic assets come from [Poly Haven](https://polyhaven.com/license) under CC0.

- [Kloppenheim 06 Pure Sky](https://polyhaven.com/a/kloppenheim_06_puresky)
- [Asphalt 02](https://polyhaven.com/a/asphalt_02) diffuse and OpenGL normal map
- [Cliff Side](https://polyhaven.com/a/cliff_side)
- [Coast Land Rocks 01](https://polyhaven.com/a/coast_land_rocks_01)

[Three.js](https://threejs.org/) is MIT licensed. Barlow Condensed, Cairo and Chakra Petch are distributed by Fontsource under the SIL Open Font License. Notices are in [THIRD_PARTY.txt](THIRD_PARTY.txt) and embedded in the portable edition.

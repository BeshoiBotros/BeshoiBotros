# APEX DRIFT

<div dir="rtl">

لعبة دريفت ثلاثية الأبعاد للمتصفح بواجهة عربية. اختر سيارة من أربع سيارات وجرّب القيادة في مدينة ليلية أو على طريق ساحلي أو داخل ساحة تدريب. تحفظ اللعبة أفضل نتيجة لكل خريطة على جهازك.

تبدأ اللعبة بسيارة **Bavaria S4**، وهي كوبيه خيالية بقوة 510 أحصنة ودفع خلفي. تتميز باستجابة سريعة للتوجيه ومساعدة إضافية لاستعادة التماسك بعد الدريفت. بإمكانك أيضًا اختيار Kairo GT أو Strada V8 أو Nebula RS.

**[تحميل اللعبة للتشغيل من ملف واحد](https://github.com/BeshoiBotros/BeshoiBotros/raw/refs/heads/apex-drift/APEX-DRIFT.zip)**

فك الضغط وافتح ملف <code>APEX-DRIFT.html</code> في متصفح حديث يدعم WebGL 2 مع تفعيل تسريع الرسومات. بعد التحميل لا تحتاج إلى اتصال بالإنترنت أو تثبيت مكتبات. على الهاتف يُفضّل اللعب بالعرض عبر خادم ويب.

![صورة من شاشة اختيار السيارة](docs/garage.png)

## الخرائط

- **Nova City** مدينة ليلية يمكنك التجول فيها بحرية. تضم سبعة شوارع في كل اتجاه، مع تقاطعات وإشارات وواجهات محلات مضاءة وانعكاسات على الأسفلت. لا توجد حركة مرور أو سيارات منافسة.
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
| فرامل اليد | Space |
| تبديل الكاميرا | C |
| إعادة السيارة إلى الطريق | R |
| إيقاف مؤقت والعودة إلى قائمة السيارات | Esc |
| كتم الصوت أو تشغيله | M |
| ملء الشاشة | F |

## أول دريفت

ابدأ بسيارة Bavaria S4 في ساحة التدريب. عند سرعة 50 إلى 65 كم/س وجّه السيارة نحو المنعطف واضغط فرامل اليد لنحو نصف ثانية. اترك فرامل اليد وخفّف التوجيه لتستقيم السيارة. إذا اتسعت زاوية الدريفت، اضغط الفرامل العادية. لها الأولوية حتى لو كنت تضغط على البنزين أو فرامل اليد.

في المدينة جرّب الانعطاف يمينًا من أول تقاطع. من وضع البداية ومع الضغط على البنزين، ابدأ التوجيه وفرامل اليد عند نحو 65 كم/س. اترك فرامل اليد بعد نحو ثانية، ثم اترك التوجيه مع استقامة السيارة في الشارع الجانبي.

تظهر نقاط السلسلة عندما تتجاوز زاوية الانزلاق 9 درجات وأنت تتقدم بسرعة أكبر من 6 م/ث. اربط الانزلاقات خلال ثانية ونصف لزيادة المضاعف حتى خمسة أضعاف. تُضاف النقاط إلى رصيدك بعد انتهاء السلسلة. الاصطدام القوي يفقدك نقاط السلسلة الجارية.

![لقطة من داخل اللعبة](docs/drive.png)

تستخدم اللعبة نموذجًا مبسطًا لفيزياء المحورين مع تماسك جانبي غير خطي وانتقال الوزن ومساعدة للتوجيه العكسي. تختلف قوة المحرك والوزن والتماسك والاستجابة لفرامل اليد بين السيارات. السيارات والخرائط خيالية. صُممت المساعدة على الفرملة لتسهيل التحكم بلوحة المفاتيح وأزرار اللمس. أرقام الأداء داخل اللعبة خاصة بالمحاكاة.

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

Car models, roads, architecture, procedural trees, road geometry, interface, sounds and driving code were created for this game. The following photographic assets come from [Poly Haven](https://polyhaven.com/license) under CC0.

- [Kloppenheim 06 Pure Sky](https://polyhaven.com/a/kloppenheim_06_puresky)
- [Asphalt 02](https://polyhaven.com/a/asphalt_02) diffuse and OpenGL normal map
- [Cliff Side](https://polyhaven.com/a/cliff_side)
- [Coast Land Rocks 01](https://polyhaven.com/a/coast_land_rocks_01)

[Three.js](https://threejs.org/) is MIT licensed. Barlow Condensed, Cairo and Chakra Petch are distributed by Fontsource under the SIL Open Font License. Notices are in [THIRD_PARTY.txt](THIRD_PARTY.txt) and embedded in the portable edition.

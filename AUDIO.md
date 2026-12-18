# Engine recordings

The three WAV banks in public/ contain edited excerpts mixed with simulated firing pulses, intake noise and exhaust resonances. The car names identify the intended in-game profiles. The recording descriptions do not verify the exact trims or model years. The supercharger whine is synthesized. These are not official manufacturer recordings.

- G82.wav uses [AUDIO M4 WAV.wav by Andreabarata](https://freesound.org/people/Andreabarata/sounds/335345/), identified as a BMW M4 in 2016. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- F90.wav uses [Car Rev by Omidzamani](https://freesound.org/people/Omidzamani/sounds/755507/), identified as a BMW M5. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The adapted F90.wav is shared under the same license. Use this edition noncommercially. For commercial use obtain permission or replace this bank and rebuild the portable archive.
- SRT.wav uses [Dodge Challenger SRT by JorisDJN](https://freesound.org/people/JorisDJN/sounds/760645/). [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The recording does not identify a Redeye.

For reproduction, use the high-quality MP3 previews of those recordings from Freesound, converted to 24 kHz mono 16-bit PCM as 335.wav, 755.wav and 760.wav respectively. Run scripts/motors.py from the directory containing these input files. It crops, resamples, filters and blends the recordings into six looping bands per car. Web Audio blends adjacent bands at constant power and adds boost, lift and shift effects. The fictional cars share the six- and eight-cylinder profiles.

Falcon X1 uses synthesized oscillators, filtered noise and wind in Web Audio. The fictional turbine sound uses no external recordings.

# Attribution and licenses

Media is downloaded at run time by `notebooks/01_prepare_data.ipynb` and is not stored in this repository.
The notebook also reads each file's license from the Wikimedia Commons API into `data/manifest/sources.json`; that file is the final word.

| Use | Source | Author | License |
|---|---|---|---|
| Door video (all clips are derived edits) | [R211 Door Closing.webm](https://commons.wikimedia.org/wiki/File:R211_Door_Closing.webm), Wikimedia Commons | Schvaxet | CC BY-SA 4.0 — derived clips are shared under the same license |
| Gunshot sounds (gun_A, gun_B) | [Gunshots 8.ogg](https://commons.wikimedia.org/wiki/File:Gunshots_8.ogg), Wikimedia Commons (from pdsounds.org) | aradlaw | Public domain |
| Dog bark (bark_A) | [Barking of a dog.ogg](https://commons.wikimedia.org/wiki/File:Barking_of_a_dog.ogg), Wikimedia Commons | Amada44 | see `sources.json` |
| Dog bark (bark_B) | [Barking of a dog 2.ogg](https://commons.wikimedia.org/wiki/File:Barking_of_a_dog_2.ogg), Wikimedia Commons | Amada44 | see `sources.json` |

Models: [LAION CLAP `larger_clap_general`](https://huggingface.co/laion/larger_clap_general),
[Microsoft X-CLIP `xclip-base-patch32`](https://huggingface.co/microsoft/xclip-base-patch32).

Related work: Tian et al., *Audio-Visual Event Localization in Unconstrained Videos*, ECCV 2018.

## Demo documentary (`scripts/make_demo_video.py`, built in Colab; not stored in the repo)
Scenes are cut, scaled to 640×360 and loudness-matched; picture and sound of each scene come from the same file.

| Scene (time in the demo) | Commons file | Author | License |
|---|---|---|---|
| Church bells (0.0–15.0 s) | [Campanes església de Sant Bartomeu i Santa Tecla de Sitges.webm](https://commons.wikimedia.org/wiki/File:Campanes_esgl%C3%A9sia_de_Sant_Bartomeu_i_Santa_Tecla_de_Sitges.webm) | Asolepascual | CC BY-SA 4.0 |
| Subway doors, no sound (15.0–24.1 s) | [R211 Door Closing.webm](https://commons.wikimedia.org/wiki/File:R211_Door_Closing.webm) | Schvaxet | CC BY-SA 4.0 |
| Rooster (24.1–34.1 s; source 15.0–25.0 s) | [A Rooster of Candi Sari, in Monochrome.webm](https://commons.wikimedia.org/wiki/File:A_Rooster_of_Candi_Sari,_in_Monochrome.webm) | Joaquim Baeta | CC BY 4.0 |
| F-16 take-off (34.1–53.6 s; source 20.5–40.0 s) | [F-16 Take off, Performance and Landing @ Farnborough Airshow 2008.ogv](https://commons.wikimedia.org/wiki/File:F-16_Take_off,_Performance_and_Landing_@_Farnborough_Airshow_2008.ogv) | Simon Green from Tadley, United Kingdom | CC BY-SA 2.0 |

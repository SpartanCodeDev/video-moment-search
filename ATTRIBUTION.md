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

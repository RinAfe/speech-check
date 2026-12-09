"""Воспроизводимое демо на системном русском голосе macOS."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from speechcheck.paths import PROJECT
from training.train_acoustic import train

# В каждой записи только одно слово. Нейтральный класс включает трудные созвучия.
WORDS = {
    "obscene": "ёбаный ебанный блядь блять бля хуй пиздец пизда ебать заебал нахуй хуйня охуеть",
    "neutral": "жёваный жёванный крот рот бляха блин блинчик хулиган страхуй песец писать "
               "мебель учёба ребята гребля корабля рубля мать снег привет кот лестница кружка",
}


def speak(text, rate, target):
    subprocess.run(["say", "-v", "Milena", "-r", str(rate), "-o", str(target),
                    "--data-format=LEI16@16000", text], check=True)


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        for label, words in WORDS.items():
            directory = Path(temp) / label
            directory.mkdir()
            for word in words.split():
                for rate in (145, 195):
                    speak(word, rate, directory / f"{word}-{rate}.wav")
        train(Path(temp), PROJECT / "models/demo.npz")
    demo = PROJECT / "demo"
    demo.mkdir(exist_ok=True)
    speak("Ебанный в рот", 177, demo / "positive.wav")
    speak("Жеванный крот", 177, demo / "negative.wav")

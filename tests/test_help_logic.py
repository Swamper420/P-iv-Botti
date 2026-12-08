import unittest

from bot.commands.help_logic import build_help_reply


class HelpLogicTests(unittest.TestCase):
    def test_builds_sorted_unique_command_list(self) -> None:
        reply = build_help_reply(("!sääkuva <kaupunki>", "!help", "!hoi", "!help"))
        self.assertEqual(
            reply,
            "<b>Käytettävissä olevat komennot</b>\n"
            "<blockquote>"
            "• <code>!help</code>\n"
            "• <code>!hoi</code>\n"
            "• <code>!sääkuva &lt;kaupunki&gt;</code>"
            "</blockquote>",
        )


if __name__ == "__main__":
    unittest.main()

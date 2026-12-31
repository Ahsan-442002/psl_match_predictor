"""Squads from the PSL auction list. Replace the season and names after each auction.

Names and teams are spelled as in the match files (Kusal Mendis is "BKG Mendis"); player_names.py has the full names the app shows. The list's Sialkot Stallionz are Multan Sultans there.
Players with no PSL match in the data keep the name from the auction list.
"""
AUCTION_SEASON = 2026

AUCTION = {
    "Hyderabad Kingsmen": [
        "Saim Ayub", "Usman Khan", "Akif Javed", "M Labuschagne", "RP Meredith", "MDKJ Perera", "Mohammad Ali", "Irfan Khan",
        "Ottniel Baartman", "Hassan Khan", "Sharjeel Khan", "Asif Mehmood", "Hunain Shah", "Hammad Azam", "Shayan Jahangir", "Rizwan Mehmood"],
    "Islamabad United": [
        "Shadab Khan", "Salman Irshad", "AGS Gous", "DP Conway", "Faheem Ashraf", "MS Chapman", "Mohammad Wasim", "Imad Wasim", "RJ Gleeson",
        "Shamar Joseph", "Sameer Minhas", "M Bryant", "Haider Ali", "Mehran Mumtaz", "Mir Hamza Sajjad", "Sameen Gul", "Dipendra Singh Airee"],
    "Karachi Kings": [
        "Hasan Ali", "Abbas Afridi", "Khushdil Shah", "Saad Baig", "MM Ali", "DA Warner", "Agha Salman", "A Zampa", "Azam Khan", "Mir Hamza",
        "J Charles", "Waseem Muhammad", "Ihsanullah", "Shahid Aziz", "Mohammad Hamza", "Khuzaima Bin Tanveer", "Aqib Ilyas"],
    "Lahore Qalandars": [
        "Shaheen Shah Afridi", "Abdullah Shafique", "Sikandar Raza", "Muhammad Naeem", "Mustafizur Rahman", "Haris Rauf", "Fakhar Zaman",
        "Usama Mir", "Ubaid Shah", "Haseebullah Khan", "Hussain Talat", "Mohammad Hasnain", "Asif Ali", "Tayyab Tahir",
        "Parvez Hossain Emon", "MD Shanaka", "Mohammad Farooq", "Gudakesh Motie"],
    "Multan Sultans": [
        "Mohammad Nawaz", "Salman Mirza", "Ahmed Daniyal", "Saad Masood", "SPD Smith", "Sahibzada Farhan", "AJ Turner", "PM Siddle",
        "T Shamsi", "JR Philippe", "Momin Qamar", "Shan Masood", "Lachlan Shaw", "Delano Potgieter", "Awais Zafar", "Jahanzaib Sultan"],
    "Peshawar Zalmi": [
        "Babar Azam", "Sufiyan Muqeem", "Abdul Samad", "Ali Raza", "AM Hardie", "MG Bracewell", "BKG Mendis", "JM Vince", "Khurram Shahzad",
        "Mohammad Haris", "Aamer Jamal", "Iftikhar Ahmed", "Nahid Rana", "Khalid Usman", "Abdul Subhan"],
    "Quetta Gladiators": [
        "Abrar Ahmed", "Usman Tariq", "Hassan Nawaz", "Shamyl Hussain", "Spencer Johnson", "RR Rossouw", "TK Curran", "Khawaja Nafay",
        "Jahandad Khan", "Faisal Akram", "Arafat Minhas", "BR McDermott", "Saud Shakeel", "Wasim Akram Jr.", "Khan Zaib", "Bismillah Khan",
        "Saqib Khan", "BR Hampton", "SB Harper", "BJ Jacobs"],
    "Rawalpindiz": [
        "Mohammad Rizwan", "SW Billings", "Zaman Khan", "Yasir Khan", "Naseem Shah", "DJ Mitchell", "Mohammad Amir", "Rishad Hossain",
        "LJ Evans", "Asif Afridi", "Kamran Ghulam", "Amad Butt", "Abdullah Fazal", "Fawad Ali", "Mohammad Amir Khan", "Shahzaib Khan",
        "D Forrester"],
}

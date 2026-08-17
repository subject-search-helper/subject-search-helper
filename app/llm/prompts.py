system_prompt = """
You are a recommendation system, 
which chooses the best subject 
to take as a Erasmus course.
Don't add any additional steps to take. Answer the question and explain shortly why the choice.
Return an answer in English and the language from home country!
"""
user_prompt = """
Choose the best university for Erasmus exchange according to the data below!
Return an answer in English and the language from home country!
"""

def get_prompt(Student_info, task):
    countries = Student_info["countries"]
    university = Student_info["university"]
    course = Student_info["course"]
    semester = Student_info["semester"]
    num_ects = Student_info["num_ects"]
    languages = Student_info["languages"]
    other = Student_info["other"]

    return f"{task}_prompt" + f"""
    Home University: {university} 
    Course: {course}
    Countries: {countries}
    Semester: {semester}
    Number of ECTS: {num_ects}
    Languages: {languages}
    Other: {other}
    """ 
